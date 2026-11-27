"""PiDIn-TTM: pipeline-distributed inference of Tiny Time Mixers (granite-tsfm TTM r2, context 512, horizon 96).

The mixing layers of TTM (backbone levels, then decoder; 8 in TTM r2) are split into contiguous ranges, one per
device. The last mixing layer of every sending device is a split layer (layer.SplitLayer): patch mixing (the
counterpart of token mixing) on the sending device, which sends one code per patch row of every channel, and
feature mixing (the counterpart of channel mixing) on the receiving device. TTM normalizes every series by its own
mean and standard deviation, which the forecast head needs: these 2 values (64 bits) per channel are sent too and
are counted in every message size.

TTM reshapes its table between backbone levels and has an adapter between backbone and decoder, so the model is
not cut into separate programs: the split layers run in pipeline mode inside TTM's own forward pass (each one
encodes its input as the sending device does and decodes the message as the receiving device does), so the
forecasts are those of the split model.

Data: standard splits (ETT: 12/4/4 months; Weather: 70/10/20%), per-channel standardization fitted on the training
part; every (window, channel) pair is one series; MSE and MAE on the standardized data.
"""
import math
import os
import shutil
import time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

from .layer import SplitLayer, spec_ttm_layer
from .mixer import split_layer_indices, split_ranges

TTM_DATASETS = ("ettm1", "ettm2", "weather")
FILES = dict(ettm1="ETTm1.csv", ettm2="ETTm2.csv", weather="weather.csv")
CHANNELS = dict(ettm1=7, ettm2=7, weather=21)
ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}"
WEATHER_HF = dict(repo_id="thuml/Time-Series-Library", repo_type="dataset", filename="weather/weather.csv")


# ------------------------------------------------------------------------------------------------ data

def data_path(root, ds):
    """<root>/ttm/<file>, or the same file name anywhere below <root>."""
    p = os.path.join(root, "ttm", FILES[ds])
    if os.path.exists(p):
        return p
    for dirpath, _, files in os.walk(root):
        if FILES[ds] in files:
            return os.path.join(dirpath, FILES[ds])
    return p


def ensure_ttm_data(root, ds, log=print):
    """Download the dataset file into <root>/ttm/ unless it is already below root. ETT: from the ETDataset GitHub
    repository; Weather: from the Hugging Face dataset thuml/Time-Series-Library (as in our experiments)."""
    if ds not in FILES:
        raise ValueError(f"dataset must be one of {list(TTM_DATASETS)}, not {ds!r}")
    p = data_path(root, ds)
    if os.path.exists(p):
        log(f"{ds}: found {p}")
        return p
    target = os.path.join(root, "ttm", FILES[ds])
    os.makedirs(os.path.dirname(target), exist_ok=True)
    log(f"{ds}: not found below {root}, downloading")
    if ds.startswith("ett"):
        urllib.request.urlretrieve(ETT_URL.format(FILES[ds]), target)
    else:
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download(**WEATHER_HF), target)
    log(f"{ds}: downloaded to {target} ({os.path.getsize(target) / 1e6:.1f} MB)")
    return target


def load_splits(root, ds, context):
    """Standard splits (ETT: 12/4/4 months; others 70/10/20), per-channel standardization fitted on train."""
    import pandas as pd
    path = data_path(root, ds)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{FILES[ds]} not found below {root}: call ensure_ttm_data() first")
    df = pd.read_csv(path)
    v = df.drop(columns=[c for c in df.columns if c.lower() == "date"]).values.astype(np.float32)
    n, sl = len(v), context
    if ds.startswith("ett"):
        u = 30 * 24 * (4 if ds.startswith("ettm") else 1)
        b = [0, 12 * u, 16 * u, 20 * u]
        rng = dict(train=(0, b[1]), val=(b[1] - sl, b[2]), test=(b[2] - sl, b[3]))
    else:
        ntr, nte = int(0.7 * n), int(0.2 * n)
        rng = dict(train=(0, ntr), val=(ntr - sl, n - nte), test=(n - nte - sl, n))
    tr = v[rng["train"][0]:rng["train"][1]]
    mu, sd = tr.mean(0), tr.std(0) + 1e-8
    return {k: torch.from_numpy((v[s:e] - mu) / sd) for k, (s, e) in rng.items()}


def smoke_splits(context, horizon, channels=3, n=1500, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n, dtype=torch.float32)[:, None]
    v = torch.sin(t / 24 * (1 + torch.arange(channels))) + 0.3 * torch.randn(n, channels, generator=g)
    a, b = int(0.6 * n), int(0.8 * n)
    return dict(train=v[:a], val=v[a - context:b], test=v[b - context:])


class Windows:
    """All (window, channel) pairs of a split; every pair is one univariate series."""

    def __init__(self, arr, sl, fl, dev):
        self.arr, self.sl, self.fl = arr.to(dev), sl, fl
        self.c = arr.shape[1]
        self.nw = arr.shape[0] - sl - fl + 1
        self.n = self.nw * self.c
        self.ts = torch.arange(sl, device=dev)
        self.tf = torch.arange(fl, device=dev) + sl

    def get(self, idx):
        w, ch = idx // self.c, idx % self.c
        return self.arr[w[:, None] + self.ts, ch[:, None]], self.arr[w[:, None] + self.tf, ch[:, None]]

    def random_batches(self, bs, steps, gen):
        for _ in range(steps):
            yield self.get(torch.randint(0, self.n, (bs,), generator=gen).to(self.arr.device))

    def all_batches(self, bs):
        for s in range(0, self.n, bs):
            yield self.get(torch.arange(s, min(s + bs, self.n), device=self.arr.device))


# ------------------------------------------------------------------------------------------------ model

def make_ttm(model_path, context, horizon, pretrained=True):
    """Pretrained TTM for the given context and horizon (granite-tsfm's get_model chooses the matching variant).
    pretrained=False: the same architecture with its initial weights."""
    import logging
    from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction
    from tsfm_public.toolkit.get_model import get_model
    logging.getLogger().setLevel(logging.WARNING)
    m0 = get_model(model_path, context_length=context, prediction_length=horizon)
    return m0 if pretrained else TinyTimeMixerForPrediction(m0.config)


def make_ttm_from_config(config_dict):
    """TTM rebuilt from a saved configuration (config.to_dict()), without downloading anything."""
    from tsfm_public.models.tinytimemixer import TinyTimeMixerConfig, TinyTimeMixerForPrediction
    return TinyTimeMixerForPrediction(TinyTimeMixerConfig.from_dict(config_dict))


def make_small_ttm(context, horizon):
    """A small randomly initialized TTM (quick test of the code)."""
    from tsfm_public.models.tinytimemixer import TinyTimeMixerConfig, TinyTimeMixerForPrediction
    torch.manual_seed(0)
    cfg = TinyTimeMixerConfig(context_length=context, patch_length=context // 8, patch_stride=context // 8,
                              num_input_channels=1, prediction_length=horizon, d_model=192, num_layers=2,
                              decoder_d_model=128, decoder_num_layers=2, adaptive_patching_levels=3,
                              expansion_factor=2, dropout=0.0, head_dropout=0.0, gated_attn=True,
                              mode="common_channel", scaling="std")
    return TinyTimeMixerForPrediction(cfg)


class Wrap(torch.nn.Module):
    """(B, context) -> (B, horizon) for univariate series."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(past_values=x[..., None]).prediction_outputs[..., 0]


def layer_slots(m):
    """(container, index) of every TinyTimeMixerLayer in forward order: backbone levels, then decoder."""
    slots = []
    for blk in m.backbone.encoder.mlp_mixer_encoder.mixers:
        slots += [(blk.mixer_layers, i) for i in range(len(blk.mixer_layers))]
    dm = m.decoder.decoder_block.mixers
    return slots + [(dm, i) for i in range(len(dm))]


def layer_shapes(m):
    """(S patches, C features) of every mixing layer."""
    out = []
    for cont, i in layer_slots(m):
        ly = cont[i]
        ly = getattr(ly, "orig", ly)
        out.append((ly.num_patches, ly.feature_mixer.mlp.fc1.in_features))
    return out


def uses_scaling(m):
    return getattr(m.config, "scaling", None) in ("std", "mean", True)


def convert_ttm(m, devices, d=6, L=4, learn_temp=True, enc_layers=1, dec_layers=2, hidden=768, splits=None,
                b_max=16):
    """Replace the last mixing layer of every sending device by a SplitLayer, in place.
    Returns (device ranges over the mixing layers, split layers in forward order, their layer indices)."""
    slots = layer_slots(m)
    rg = split_ranges(len(slots), devices, splits)
    idx = split_layer_indices(rg)
    layers = []
    dev = next(m.parameters()).device
    for i in idx:
        cont, j = slots[i]
        ly = SplitLayer(spec_ttm_layer(cont[j]), cont[j], d=d, L=L, learn_temp=learn_temp, enc_layers=enc_layers,
                        dec_layers=dec_layers, hidden=hidden, b_max=b_max)
        cont[j] = ly.to(dev)
        layers.append(ly)
    return rg, layers, idx


# ------------------------------------------------------------------------------------------------ messages

def boundary_messages(shapes, split_idx, kind, n_codes=4096, side=True):
    """Bits that every split point transmits per channel of one series. kind: codes (S codes of b bits) or fp32
    (S x C activations). side: + the series' mean and standard deviation (2 FP32 values, 64 bits)."""
    res = []
    for i in split_idx:
        S, C = shapes[i]
        b = S * math.ceil(math.log2(n_codes)) if kind == "codes" else 32 * S * C
        res.append(dict(split_after_layer=i + 1, patches=S, features=C, bits=b + (64 if side else 0)))
    return res


# ------------------------------------------------------------------------------------------------ train / evaluate

@torch.no_grad()
def evaluate(w, ds, bs, layers=None):
    """MSE / MAE of the model. With the split layers given: also of the split model run from codes (pipeline mode),
    and how many series' forecasts differ between the two."""
    w.eval()
    for ly in layers or []:
        ly.compile_pipeline()
        ly.pipeline = False
    acc = dict(se=0.0, ae=0.0, pse=0.0, pae=0.0, n=0.0, nser=0, ndiff=0, maxdiff=0.0)
    for x, y in ds.all_batches(bs):
        p = w(x)
        acc["se"] += float(((p - y) ** 2).sum())
        acc["ae"] += float((p - y).abs().sum())
        acc["n"] += y.numel()
        if layers:
            for ly in layers:
                ly.pipeline = True
            pt = w(x)
            for ly in layers:
                ly.pipeline = False
            acc["pse"] += float(((pt - y) ** 2).sum())
            acc["pae"] += float((pt - y).abs().sum())
            dif = (pt - p).abs()
            acc["maxdiff"] = max(acc["maxdiff"], float(dif.max()))
            acc["nser"] += dif.shape[0]
            acc["ndiff"] += int((dif.max(-1).values > 1e-4).sum())
    res = dict(mse=acc["se"] / acc["n"], mae=acc["ae"] / acc["n"])
    if layers:
        res.update(pipeline_mse=acc["pse"] / acc["n"], pipeline_mae=acc["pae"] / acc["n"],
                   frac_series_differing=acc["ndiff"] / max(1, acc["nser"]), max_abs_diff=acc["maxdiff"])
    return res


def train_ttm(w, tr, va, epochs, opt, bs, steps_per_epoch, seed, aux=None, teacher=None, feat_mods=None,
              kd=1.0, feat=1.0, patience=3, log=print):
    """MSE training, warm-up-free cosine schedule over the maximum epochs, gradient clipping, best validation MSE
    kept, early stop after `patience` epochs without improvement. With a teacher: + kd * MSE to the teacher's
    forecast + feat * relative squared error of the outputs of feat_mods (student module, teacher module) pairs."""
    steps = max(1, min(steps_per_epoch, tr.n // bs))
    total = epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    gen = torch.Generator().manual_seed(seed)
    params = [p for g in opt.param_groups for p in g["params"]]
    fs, ft, hooks = {}, {}, []
    for k, (ms, mt) in enumerate(feat_mods or []):
        hooks.append(ms.register_forward_hook(lambda mod, i, o, k=k: fs.__setitem__(k, o)))
        hooks.append(mt.register_forward_hook(lambda mod, i, o, k=k: ft.__setitem__(k, o)))
    best, best_state, best_ep, hist = None, None, 0, []
    for ep in range(epochs):
        w.train()
        t0, tot = time.time(), 0.0
        for x, y in tr.random_batches(bs, steps, gen):
            p = w(x)
            loss = F.mse_loss(p, y)
            if aux is not None:
                loss = loss + aux()
            if teacher is not None:
                with torch.no_grad():
                    pt = teacher(x)
                loss = loss + kd * F.mse_loss(p, pt)
                if fs:
                    loss = loss + feat * sum(F.mse_loss(fs[k], ft[k]) / ft[k].pow(2).mean().clamp(min=1e-8)
                                             for k in fs) / len(fs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        v = evaluate(w, va, 4 * bs)["mse"]
        hist.append(dict(epoch=ep + 1, train_loss=tot / steps, val_mse=v, time_s=time.time() - t0))
        log(f"  epoch {ep + 1}/{epochs} loss {tot / steps:.4f} val mse {v:.4f} ({time.time() - t0:.0f} s)")
        if best is None or v < best:
            best, best_ep = v, ep + 1
            best_state = {k: t.detach().clone() for k, t in w.state_dict().items()}
        elif patience and ep + 1 - best_ep >= patience:
            log(f"  no improvement for {patience} epochs: stop")
            break
    for h in hooks:
        h.remove()
    if best_state is not None:
        w.load_state_dict(best_state)
    return hist, best_ep, best


def train_code_ttm(w, tr, va, epochs, opt, bs, steps_per_epoch, seed, layers, teacher=None, loss_mode="match",
                   log=print):
    """Stage 1 of two-stage training (TTM): only the code parameters are trainable (the caller freezes the rest).
    loss_mode "match": sum over the split layers of the relative squared error between the layer's output with codes
    and the original layer's output on the same input; "logits": squared error to the original model's forecast;
    "match+logits": both. Cosine schedule; the weights of the epoch with the lowest validation MSE are kept.
    Returns (history, best epoch, best validation MSE)."""
    use_out, use_match = "logits" in loss_mode, "match" in loss_mode
    if use_out:
        assert teacher is not None
    steps = max(1, min(steps_per_epoch, tr.n // bs))
    total = epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: 0.5 * (1 + math.cos(math.pi * min(s_, total) / total)))
    gen = torch.Generator().manual_seed(seed)
    params = [p for g in opt.param_groups for p in g["params"]]
    best, best_state, best_ep, hist = None, None, 0, []
    for ep in range(epochs):
        w.train()
        for ly in layers:
            ly.match = use_match
        t0, tot = time.time(), 0.0
        for x, _ in tr.random_batches(bs, steps, gen):
            p = w(x)
            loss = p.new_zeros(())
            if use_match:
                loss = loss + sum(ly.last_match for ly in layers)
            if use_out:
                with torch.no_grad():
                    pt = teacher(x)
                loss = loss + F.mse_loss(p, pt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        for ly in layers:
            ly.match = False
        v = evaluate(w, va, 4 * bs)["mse"]
        hist.append(dict(epoch=ep + 1, code_loss=tot / steps, val_mse=v, time_s=time.time() - t0))
        log(f"  CODE epoch {ep + 1}/{epochs} {loss_mode} loss {tot / steps:.4f} val mse {v:.4f} ({time.time() - t0:.0f} s)")
        if best is None or v < best:
            best, best_ep = v, ep + 1
            best_state = {k: t.detach().clone() for k, t in w.state_dict().items()}
    if best_state is not None:
        w.load_state_dict(best_state)
    return hist, best_ep, best
