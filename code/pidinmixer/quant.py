"""Row codes of PiDIn-Mixer.

GridCodeQuantizer: every row u (C numbers) is projected to d numbers, y = A u + a (plus an optional encoder MLP);
each number gets a level (0 .. L-1) by counting the fixed thresholds it exceeds; the d levels form one integer code
(mixed radix, K = L^d codes, b = d log2 L bits). The code is mapped back to a row by a linear decoder plus an
optional decoder MLP, r(w) = B w + b + g(w), where w are the values of the levels. Training uses the hard levels in
the forward pass and a soft count of passed thresholds (sigmoids with a learned temperature per dimension) in the
backward pass. Calibration initializes A from the leading principal components of collected rows.
"""
import math

import torch
import torch.nn as nn


class Collectable(nn.Module):
    """Base class with the collect mode used for k-means calibration."""

    max_collect = 65536

    def __init__(self):
        super().__init__()
        self.collecting = False
        self._buf = []

    def _store(self, v):
        have = sum(b.shape[0] for b in self._buf)
        if have < self.max_collect:
            self._buf.append(v.detach()[: self.max_collect - have].float().clone())  # copy: do not keep the batch alive


class ResidualMLP(nn.Module):
    """MLP correction added to a linear map: Linear(in, h) -> GELU -> [Linear(h, h) -> GELU] x (layers - 2) ->
    Linear(h, out), optional LayerNorm on the input. The last layer starts at zero, so at initialization the
    combined map equals the linear map alone."""

    def __init__(self, d_in, d_out, layers=2, hidden=768, norm=False):
        super().__init__()
        assert layers >= 2
        mods = [nn.LayerNorm(d_in)] if norm else []
        mods += [nn.Linear(d_in, hidden), nn.GELU()]
        for _ in range(layers - 2):
            mods += [nn.Linear(hidden, hidden), nn.GELU()]
        last = nn.Linear(hidden, d_out)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*mods, last)

    def forward(self, x):
        return self.net(x)


class GridCodeQuantizer(Collectable):
    """Projection followed by one scalar quantizer per projected dimension (a product code).
    levels: number of levels of each projected dimension; K = prod(levels) codes, mixed-radix index.
    The level of dimension i is the number of its thresholds below y_i (comparisons only).
    learned=False: thresholds at logit((m + 0.5) / (L_i - 1)) and centred level values 2l/(L_i - 1) - 1, i.e. the
                   fixed grid of ProjRoundQuantizer (allows different L_i per dimension).
    learned=True : thresholds and per-level values are parameters. Calibration puts the thresholds at
                   equal-mass quantiles of the projected calibration data (every level used equally) and the
                   values at the bin means; training moves both by gradients.
    Training: straight-through levels with a soft count of passed thresholds as the surrogate."""

    def __init__(self, dim, levels, learned=False, learn_temp=False, enc_layers=1, dec_layers=1, hidden=768):
        super().__init__()
        levels = [int(x) for x in levels]
        assert all(x >= 2 for x in levels)
        self.D, self.levels_per_dim, self.learned, self.learn_temp = dim, levels, learned, learn_temp
        self.d, self.K, self.G = len(levels), int(math.prod(levels)), 1
        self.bits = math.ceil(math.log2(self.K))          # bits of one code
        self.indexable = self.K <= 2 ** 62               # one int64 index per code; larger codes are sent as levels
        Lmax = max(levels)
        self.proj, self.dec = nn.Linear(dim, self.d), nn.Linear(self.d, dim)
        # optional MLP corrections (residual, start at zero): encoder runs on the sending device; decoder only
        # when the tables are compiled (its outputs for all K codes are stored), so it costs nothing at inference
        self.enc_mlp = ResidualMLP(dim, self.d, enc_layers, hidden, norm=True) if enc_layers > 1 else None
        self.dec_mlp = ResidualMLP(self.d, dim, dec_layers, hidden) if dec_layers > 1 else None
        self.register_buffer("radix", torch.tensor([math.prod(levels[:i]) if self.indexable else 0
                                                    for i in range(self.d)]), persistent=False)
        self.register_buffer("Lvec", torch.tensor(levels), persistent=False)
        tmask = torch.zeros(self.d, Lmax - 1, dtype=torch.bool)
        vmask = torch.zeros(self.d, Lmax, dtype=torch.bool)
        th, vals = [], []
        for i, L in enumerate(levels):
            tmask[i, :L - 1] = True
            vmask[i, :L] = True
            th.append(torch.logit((torch.arange(L - 1, dtype=torch.float) + 0.5) / (L - 1)))
            vals.append(2 * torch.arange(L, dtype=torch.float) / (L - 1) - 1)
        self.register_buffer("tmask", tmask, persistent=False)
        self.register_buffer("vmask", vmask, persistent=False)
        th, vals = torch.cat(th), torch.cat(vals)
        if learned:
            self.th_flat, self.val_flat = nn.Parameter(th), nn.Parameter(vals)
        else:
            self.register_buffer("th_flat", th)
            self.register_buffer("val_flat", vals)
        self.register_buffer("eval_counts", torch.zeros(1, self.K if self.K <= 2 ** 20 else 1), persistent=False)
        self.track, self.bypass, self.last_idx, self.last_loss = False, False, None, None
        if learn_temp:                               # temperature of each dimension's soft surrogate, learned
            self.log_tau = nn.Parameter(torch.log(self._tau_from_thresholds()))

    @torch.no_grad()
    def _tau_from_thresholds(self):
        """Fixed rule: half the mean gap between neighbouring thresholds of each dimension (0.5 if one threshold)."""
        th = self.thresholds()
        fin = torch.isfinite(th)
        both = fin[:, 1:] & fin[:, :-1]
        gaps = torch.where(both, th[:, 1:] - th[:, :-1], torch.zeros_like(th[:, 1:]))
        n = both.sum(-1).clamp(min=1)
        tau = (0.5 * gaps.sum(-1) / n).clamp(min=0.05)
        return torch.where(both.any(-1), tau, torch.full_like(tau, 0.5))

    def thresholds(self):
        pad = torch.full(self.tmask.shape, float("inf"), device=self.th_flat.device, dtype=self.th_flat.dtype)
        return pad.masked_scatter(self.tmask, self.th_flat).sort(dim=-1).values          # (d, Lmax - 1)

    def values(self):
        pad = torch.zeros(self.vmask.shape, device=self.val_flat.device, dtype=self.val_flat.dtype)
        return pad.masked_scatter(self.vmask, self.val_flat)                                # (d, Lmax)

    def levels(self, y):
        """(soft surrogate, hard level) per projected dimension; the hard level counts passed thresholds."""
        th = self.thresholds()
        hard = (y[..., :, None] > th).sum(-1).to(y.dtype)
        if not self.training:
            return hard, hard
        tau = self.log_tau.exp().clamp(min=1e-3) if self.learn_temp else self._tau_from_thresholds()
        soft = torch.sigmoid((y[..., :, None] - th) / tau[:, None]).sum(-1)
        return soft, hard

    def code_levels(self, idx):
        return ((idx[..., None] // self.radix) % self.Lvec).float()

    def decode_levels(self, r):
        vals = self.values()
        rl = torch.minimum(r.detach().round().long().clamp(min=0), self.Lvec - 1)
        ar = torch.arange(self.d, device=r.device)
        base = vals[ar, rl]
        slope = ((vals[ar, self.Lvec - 1] - vals[:, 0]) / (self.Lvec - 1).clamp(min=1)).detach()
        w = base + (r - r.detach()) * slope
        out = self.dec(w)
        return out + self.dec_mlp(w) if self.dec_mlp is not None else out

    def project(self, z):
        """Map to the d-dimensional space before the thresholds: linear map plus the optional encoder MLP."""
        y = self.proj(z)
        return y + self.enc_mlp(z) if self.enc_mlp is not None else y

    def forward(self, z):
        if self.bypass:
            self.last_loss = None
            return z, None, z.new_zeros(())
        if self.collecting:
            self._store(z.reshape(-1, 1, self.D))
            return z, None, z.new_zeros(())
        s, r = self.levels(self.project(z))
        q = s + (r - s).detach() if self.training else r
        idx = (r.long() * self.radix).sum(-1) if self.indexable else None
        if not self.training and self.track and idx is not None and self.K <= 2 ** 20:
            self.eval_counts += torch.bincount(idx.reshape(-1), minlength=self.K)[None].float()
        self.last_idx, self.last_loss = (idx[..., None] if idx is not None else None), z.new_zeros(())
        return self.decode_levels(q), self.last_idx, self.last_loss

    @torch.no_grad()
    def init_from_collected(self, generator=None, iters=None):
        if not self._buf:
            return
        v = torch.cat(self._buf, 0)[:, 0][:50000]
        self._buf = []
        mu = v.mean(0)
        _, S, Vh = torch.linalg.svd(v - mu, full_matrices=False)
        V = Vh[:self.d].t()
        sd = (S[:self.d] / math.sqrt(v.shape[0])).clamp(min=1e-6)
        self.proj.weight.copy_((V * (1.5 / sd)).t())
        self.proj.bias.copy_(-(mu @ V) * (1.5 / sd))
        self.dec.bias.copy_(mu)
        if not self.learned:
            self.dec.weight.copy_(V * (sd * 2.3 / 1.5))
            return
        y = v @ self.proj.weight.t() + self.proj.bias                                    # (N, d)
        ths, vals = [], []
        for i, L in enumerate(self.levels_per_dim):
            t = torch.quantile(y[:, i], torch.arange(1, L, dtype=y.dtype, device=y.device) / L)
            b = (y[:, i, None] > t).sum(-1)
            m = torch.stack([y[b == l, i].mean() if (b == l).any() else t[min(l, L - 2)] for l in range(L)])
            ths.append(t)
            vals.append(m)
        self.th_flat.copy_(torch.cat(ths))
        self.val_flat.copy_(torch.cat(vals))
        self.dec.weight.copy_(V * (sd / 1.5))                                            # y units back to inputs
        if self.learn_temp:
            self.log_tau.copy_(torch.log(self._tau_from_thresholds()))

    def usage(self):
        """Fraction of the K codes used since eval_counts was reset."""
        return float((self.eval_counts > 0).float().mean())
