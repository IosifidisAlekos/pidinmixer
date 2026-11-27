"""The split layer of PiDIn-Mixer and what each device stores for it.

A Mixer layer on X (N tokens x D channels):  U = X + Tok(LN1(X)) per column,  Y = U + Ch(LN2(U)) per row.
The split layer is divided between its two sublayers:
  sending device   : U = X + Tok(LN1(X)) as usual; every row u_t of U is coded (projection and thresholds); only the
                     codes are sent (for codes longer than b_max bits: the d levels of every token).
  receiving device : codes of up to b_max bits: Y[code] read from a table, filled once with the decoder and the
                     channel-mixing sublayer for every code, Y[k] = r(k) + Ch(LN2(r(k)));
                     longer codes: no table; the row r(w) is rebuilt with the decoder and the channel-mixing
                     sublayer is computed as an ordinary layer.
In both cases the receiving device computes the same output as the converted model (the model trained with the
codes in its split layers).
"""
import torch
import torch.nn as nn

from .quant import GridCodeQuantizer


class LayerSpec:
    """The four parts of a trained Mixer layer, each applied along the last dimension."""

    def __init__(self, norm1, tok, norm2, ch, S, C):
        self.norm1, self.tok, self.norm2, self.ch, self.S, self.C = norm1, tok, norm2, ch, S, C


def spec_timm_block(blk, S, C):
    """timm MixerBlock: x + mlp_tokens(norm1(x)^T)^T, then x + mlp_channels(norm2(x)) (drop_path off in eval)."""
    return LayerSpec(blk.norm1, blk.mlp_tokens, blk.norm2, blk.mlp_channels, S, C)


def spec_ttm_layer(layer, S=None, C=None):
    """granite-tsfm TinyTimeMixerLayer (mode 'common_channel', no self-attention): patch_mixer then feature_mixer,
    each norm -> MLP -> optional gate -> residual. The norms act on the last dimension (LayerNorm or BatchNorm)."""
    assert layer.mode != "mix_channel" and not layer.patch_mixer.self_attn and layer.num_patches > 1, \
        "only common_channel TTM layers without self-attention are supported"
    S = S or layer.num_patches
    C = C or layer.feature_mixer.mlp.fc1.in_features
    pm, fm = layer.patch_mixer, layer.feature_mixer

    def norm_rows(norm):
        return lambda v: norm(v.reshape(1, -1, 1, v.shape[-1])).reshape(v.shape)

    def mlp_gate(block):
        def f(v):
            h = block.mlp(v)
            return block.gating_block(h) if block.gated_attn else h
        return f
    return LayerSpec(norm_rows(pm.norm), mlp_gate(pm), norm_rows(fm.norm), mlp_gate(fm), S, C)


class SplitLayer(nn.Module):
    """Mixer layer split between its two sublayers. The token-mixing sublayer runs as usual on the sending device,
    U = X + Tok(LN1(X)); every row of U is coded (projection and thresholds, one code per row, the only data sent);
    the channel-mixing sublayer runs on the receiving device, from a table (codes of up to b_max bits) or after the
    decoder (longer codes). `orig` keeps the trained layer; `qr` is the row-code quantizer."""
    pipeline = False      # True: run through encode()/decode(), as the two devices do (set by set_pipeline)
    match = False         # True: also compare the output with the original layer's output (step 1 of training)

    def __init__(self, spec, modules, d=6, L=4, code_levels=None, learned=False, learn_temp=False, enc_layers=1,
                 dec_layers=1, hidden=768, b_max=16):
        super().__init__()
        if not 0 <= b_max <= 30:
            raise ValueError(f"b_max must be between 0 and 30 bits (a table of 2^b_max rows), not {b_max}")
        self.spec, self.orig, self.b_max = spec, modules, b_max
        lv = list(code_levels) if code_levels else [L] * d
        self.qr = GridCodeQuantizer(spec.C, lv, learned, learn_temp, enc_layers, dec_layers, hidden)

    def quantizers(self):
        return [self.qr]

    def token_mixed(self, x):
        sp = self.spec
        return x + sp.tok(sp.norm1(x).transpose(-1, -2)).transpose(-1, -2)

    @torch.no_grad()
    def compile_pipeline(self):
        self._send, self._recv = compile_boundary(self)

    def forward(self, x):                                           # x: (..., S, C)
        if self.pipeline:
            sh = x.shape
            msg = encode(self._send, x.reshape(-1, sh[-2], sh[-1]))
            return decode(self._recv, msg).reshape(sh)
        r, _, _ = self.qr(self.token_mixed(x))
        out = r + self.spec.ch(self.spec.norm2(r))
        if self.match:                                  # relative squared error to the original layer, same input
            with torch.no_grad():
                ref = self.orig(x)
            self.last_match = ((out - ref) ** 2).mean() / ref.pow(2).mean().clamp(min=1e-8)
        return out

    def aux_loss(self):
        return 0.0


def calibrate(model, layers, batches, gen=None):
    """Initialize the quantizers of the given split layers one at a time, in data order: each sees the inputs it
    will receive when the quantizers before it are active (later ones pass their input through unchanged)."""
    model.eval()
    for ly in layers:
        for q in ly.quantizers():
            q.bypass = True
    with torch.no_grad():
        for ly in layers:
            for q in ly.quantizers():
                q.bypass, q.collecting = False, True
                for xb in batches:
                    model(xb)
                q.collecting = False
                q.init_from_collected(generator=gen)


def set_pipeline(layers, on=True):
    """Run the split layers through encode()/decode() (on=True), as the devices do, or as in training."""
    for ly in layers:
        if on:
            ly.compile_pipeline()
        ly.pipeline = on


# ------------------------------------------------------------------------------------------------ tables

def uses_table(ly):
    """Whether the receiving device reads the split layer's output from a table (codes of up to b_max bits)."""
    return ly.qr.indexable and ly.qr.bits <= ly.b_max


@torch.no_grad()
def compile_boundary(ly):
    """What each device stores for one split layer. Returns (send, recv).
    send: the layer (its token-mixing sublayer and the projection run on the sending device) and the thresholds.
    recv: dict(Y=table) with Y[k] = r(k) + Ch(LN2(r(k))) for every code k, or, for codes longer than b_max bits,
          dict(half_recv=layer): the receiving device rebuilds each row with the decoder and computes the
          channel-mixing sublayer as an ordinary layer."""
    qr = ly.qr
    if not uses_table(ly):
        return dict(half=ly, thr=qr.thresholds().clone()), dict(half_recv=ly)
    rows = qr.decode_levels(qr.code_levels(torch.arange(qr.K, device=qr.radix.device)))    # (K, C)
    Y = rows + ly.spec.ch(ly.spec.norm2(rows))
    return dict(half=ly, thr=qr.thresholds().clone(), radr=qr.radix.clone()), dict(Y=Y)


def table_bytes(t):
    """Bytes a device stores for one split layer: the table, or the weights it runs (sending device: token-mixing
    sublayer and encoder; receiving device without table: decoder and channel-mixing sublayer)."""
    b = sum(v.numel() * v.element_size() for v in t.values() if torch.is_tensor(v))
    if "half_recv" in t:
        o, qr = t["half_recv"].orig, t["half_recv"].qr
        mods = [getattr(o, n) for n in ("norm2", "mlp_channels", "feature_mixer") if hasattr(o, n)]
        mods += [qr.dec] + ([qr.dec_mlp] if qr.dec_mlp is not None else [])
        b += sum(p.numel() * p.element_size() for mod in mods for p in mod.parameters())
    if "half" in t:
        o, qr = t["half"].orig, t["half"].qr
        mods = [getattr(o, n) for n in ("norm1", "mlp_tokens", "patch_mixer") if hasattr(o, n)]
        mods += [qr.proj] + ([qr.enc_mlp] if qr.enc_mlp is not None else [])
        b += sum(p.numel() * p.element_size() for mod in mods for p in mod.parameters())
    return b


# ------------------------------------------------------------------------------------------------ inference

def _codes(y, th, rad):
    """Code index of projected vectors y (..., d): level = number of thresholds exceeded, mixed radix."""
    return ((y[..., :, None] > th).sum(-1) * rad).sum(-1)


@torch.no_grad()
def encode(send, x):
    """Sending device: input X (B, S, C) of the split layer -> one code per token (B, S), or, for codes longer than
    b_max bits, the d levels of every token (B, S, d). This is the only data sent."""
    ly = send["half"]
    y = ly.qr.project(ly.token_mixed(x))                 # token mixing as usual, then project each row of U
    if "radr" not in send:                               # long codes: the d level indices of every token
        return (y[..., :, None] > send["thr"]).sum(-1).to(torch.uint8)
    return _codes(y, send["thr"], send["radr"])


@torch.no_grad()
def decode(recv, codes):
    """Receiving device: codes (B, S) or levels (B, S, d) -> output rows (B, S, C) of the split layer."""
    if "half_recv" in recv:                              # long codes: rebuild rows, then the channel-mixing sublayer
        ly = recv["half_recv"]
        r = ly.qr.decode_levels(codes.float())
        return r + ly.spec.ch(ly.spec.norm2(r))
    return recv["Y"][codes.long()]
