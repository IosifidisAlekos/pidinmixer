"""PiDIn-MLP-Mixer: pipeline-distributed inference of a timm MLP-Mixer over P devices.

The L layers (timm: blocks) are split into P contiguous ranges, one per device (split_ranges). The last layer of every
sending device is a split layer (layer.SplitLayer): its token-mixing sublayer runs on the sending device, which
sends one code per token (or the d levels of every token for codes longer than b_max bits); the receiving device
obtains the output of the channel-mixing sublayer from these codes and continues with its ordinary layers.
Device 0 also runs the patch embedding (stem); the last device also runs the final normalization and the head.
"""
import math

import torch
import torch.nn as nn

from .layer import SplitLayer, compile_boundary, decode, encode, spec_timm_block, table_bytes


def make_model(arch, num_classes, pretrained=True, img=224):
    """timm MLP-Mixer with a new head of num_classes outputs. Returns (model, input mean, input std)."""
    import timm
    kw = {} if img == 224 else dict(img_size=img)
    m = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, **kw)
    cfg = getattr(m, "pretrained_cfg", {}) or {}
    return m, cfg.get("mean", (0.5, 0.5, 0.5)), cfg.get("std", (0.5, 0.5, 0.5))


def dims(m):
    """(N tokens, D channels) of a timm MlpMixer."""
    b = m.blocks[0]
    b = getattr(b, "orig", b)
    return b.mlp_tokens.fc1.in_features, b.norm1.normalized_shape[0]


def split_ranges(n_layers, devices, splits=None):
    """Contiguous split: device i gets layers [start_i, end_i) (0-based). Balanced by default; with splits (layer
    counts after which the model is split, e.g. [4, 8] for 12 layers: devices 1-4, 5-8, 9-12) as given."""
    if splits:
        cut = [0] + [int(k) for k in splits] + [n_layers]
        if any(b <= a for a, b in zip(cut, cut[1:])):
            raise ValueError(f"split points must increase strictly within 1..{n_layers - 1}: {list(splits)}")
        if devices is not None and devices != len(cut) - 1:
            raise ValueError(f"{len(splits)} split points give {len(cut) - 1} devices, not {devices}")
        return [(cut[i], cut[i + 1]) for i in range(len(cut) - 1)]
    cut = [round(i * n_layers / devices) for i in range(devices + 1)]
    return [(cut[i], cut[i + 1]) for i in range(devices)]


def split_layer_indices(ranges):
    """Index of the split layer of every sending device (its last layer)."""
    return [e - 1 for _, e in ranges[:-1]]


def convert_mixer(m, devices, d=6, L=4, learn_temp=True, enc_layers=1, dec_layers=2, hidden=768, splits=None,
                  b_max=16):
    """Replace the split layer of every sending device by a SplitLayer, in place.
    Returns (device ranges, split layers in forward order)."""
    S, C = dims(m)
    rg = split_ranges(len(m.blocks), devices, splits)
    layers = []
    for i in split_layer_indices(rg):
        ly = SplitLayer(spec_timm_block(m.blocks[i], S, C), m.blocks[i], d=d, L=L, learn_temp=learn_temp,
                        enc_layers=enc_layers, dec_layers=dec_layers, hidden=hidden, b_max=b_max)
        m.blocks[i] = ly
        layers.append(ly)
    return rg, layers


# ------------------------------------------------------------------------------------------------ message sizes

def code_bits(n_codes):
    """Bits of one code (b = ceil(log2 K); b = d log2 L for L a power of two)."""
    return math.ceil(math.log2(n_codes))


def message_bits(kind, S, C, n_codes=4096):
    """Bits one split point transmits per input: codes (S codes of b bits) or S x C activations in FP32."""
    return dict(codes=S * code_bits(n_codes), fp32=32 * S * C)[kind]


# ------------------------------------------------------------------------------------------------ pipeline

class Pipeline(nn.Module):
    """Per-device computation of the split model. stage(i, inp) runs device i on its input (images for device 0,
    the received codes otherwise) and returns its message (or the class scores on the last device); run(x) chains
    all devices. compile() builds what the devices store (tables or decoders) from the converted model."""

    def __init__(self, m, devices, splits=None):
        super().__init__()
        self.m = m
        self.S, self.C = dims(m)
        self.ranges = split_ranges(len(m.blocks), devices, splits)
        self.devices = len(self.ranges)
        self.split_idx = split_layer_indices(self.ranges)
        self.tables = None

    @torch.no_grad()
    def compile(self):
        self.tables = [compile_boundary(self.m.blocks[i]) for i in self.split_idx]
        self.n_codes = self.m.blocks[self.split_idx[0]].qr.K
        return self

    def dense_range(self, i):
        """Layers that device i runs as ordinary layers (the split layer of a sending device runs through encode)."""
        s, e = self.ranges[i]
        return s, (e - 1 if i < self.devices - 1 else e)

    @torch.no_grad()
    def stage(self, i, inp):
        """Device i. Input: images (device 0) or the received message. Output: message or class scores."""
        m = self.m
        h = m.stem(inp) if i == 0 else decode(self.tables[i - 1][1], inp)
        s, e = self.dense_range(i)
        for b in range(s, e):
            blk = m.blocks[b]
            h = blk.orig(h) if isinstance(blk, SplitLayer) else blk(h)
        if i == self.devices - 1:
            return m.head(m.norm(h).mean(1))
        msg = encode(self.tables[i][0], h)
        # one integer per token (int32: codes of up to 31 bits), or the d levels of every token (uint8)
        return msg if msg.dtype == torch.uint8 else msg.to(torch.int32)

    @torch.no_grad()
    def run(self, x):
        out = x
        for i in range(self.devices):
            out = self.stage(i, out)
        return out

    def device_bytes(self):
        """Memory each device needs: weights of its ordinary layers (and stem / head) plus what it stores for the
        split layers (tables, or the weights it runs for them)."""
        m, res = self.m, []
        for i in range(self.devices):
            s, e = self.dense_range(i)
            mods = [m.blocks[b] for b in range(s, e)]
            mods = [b.orig if isinstance(b, SplitLayer) else b for b in mods]
            if i == 0:
                mods.append(m.stem)
            if i == self.devices - 1:
                mods += [m.norm, m.head]
            w = sum(p.numel() * p.element_size() for mod in mods for p in mod.parameters())
            t = 0
            if self.tables is not None:
                if i < self.devices - 1:
                    t += table_bytes(self.tables[i][0])
                if i > 0:
                    t += table_bytes(self.tables[i - 1][1])
            res.append(dict(device=i, layers=list(range(*self.ranges[i])), weight_bytes=w, split_layer_bytes=t))
        return res
