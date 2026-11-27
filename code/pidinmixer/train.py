"""Training loops and evaluation of PiDIn-MLP-Mixer (image classification).

train      : fine-tuning of the original model; mixed precision, warm-up + cosine schedule, gradient clipping;
             the weights of the best validation epoch are kept.
train_code : step 1 of the conversion: only the code is trained (the original weights frozen); loss "match"
             (relative squared error of the split layers' outputs), "logits" (distillation from the original
             model's class scores) or "match+logits".
train_qat  : step 2: all parameters; cross-entropy + distillation from the original model (softened class scores,
             temperature kd_T); the weights of the best validation epoch are kept.
predict    : accuracy and predictions, optionally through another forward function (e.g. Pipeline.run).
The settings object `a` provides max_steps, kd_T, kd_alpha, distill ("logits") and feat_layers / feat_beta (used
only with distill "features" or "logits+features").
"""
import math
import time

import torch
import torch.nn.functional as F


def train(m, dl, epochs, opt, dev, amp, aux=None, max_steps=-1, log=print, val_dl=None, accum=1, label_smoothing=0.0):
    """Returns (history, best epoch); with val_dl the weights of the best validation epoch are kept.
    accum > 1: gradients of `accum` batches are summed before each optimizer step (same effective batch)."""
    hist, best, best_state, best_ep = [], None, None, epochs
    per_ep = max(1, len(dl) // accum)
    steps = epochs * per_ep if max_steps < 0 else min(max_steps, epochs * per_ep)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    step = 0
    for ep in range(epochs):
        m.train()
        t0, tot, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for bi, (xb, yb) in enumerate(dl):
            if step >= steps:
                break
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(m(xb), yb, label_smoothing=label_smoothing)
            if aux is not None:
                loss = loss + aux()
            scaler.scale(loss / accum).backward()
            tot, n = tot + loss.item(), n + 1
            if (bi + 1) % accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
        rec = dict(epoch=ep + 1, train_loss=tot / max(n, 1), time_s=time.time() - t0)
        if val_dl is not None:
            rec["val_acc"] = predict(m, val_dl, dev)[0]
            if best is None or rec["val_acc"] > best:
                best, best_ep = rec["val_acc"], ep + 1
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in m.state_dict().items()}
        hist.append(rec)
        log(f"  epoch {ep + 1}/{epochs} loss {rec['train_loss']:.4f}"
            + (f" val acc {rec['val_acc']:.4f}" if "val_acc" in rec else "") + f" ({rec['time_s']:.0f} s)")
    if best_state is not None:
        m.load_state_dict(best_state)
    return hist, best_ep


def train_code(m, dl, val_dl, epochs, opt, dev, layers, a, log=print, teacher=None, loss_mode="match"):
    """Stage 1 of two-stage training (MLP-Mixer): only the code parameters are trainable (the caller freezes the rest).
    loss_mode "match": sum over the split layers of the relative squared error between the layer's output with codes
    and the original layer's output on the same input (the forward pass stops after the last split layer);
    "logits": distillation from the original model's class scores (temperature a.kd_T) through the frozen network;
    "match+logits": both. Keeps the weights of the epoch with the best validation accuracy of the whole model.
    Returns (history, best epoch)."""
    use_logits = "logits" in loss_mode
    if use_logits:
        assert teacher is not None
    last = max(i for i, b in enumerate(m.blocks) if b in layers)
    per_ep = len(dl)
    steps = epochs * per_ep if a.max_steps < 0 else min(a.max_steps, epochs * per_ep)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s_: (s_ + 1) / warm if s_ < warm else 0.5 * (1 + math.cos(math.pi * (s_ - warm) / max(1, steps - warm))))
    params = [p for g in opt.param_groups for p in g["params"]]
    for ly in layers:
        ly.match = True
    hist, best, best_state, best_ep, step = [], None, None, 0, 0
    try:
        for ep in range(epochs):
            m.train()
            t0, tot, n = time.time(), 0.0, 0
            for xb, _ in dl:
                if step >= steps:
                    break
                xb = xb.to(dev, non_blocking=True)
                if use_logits:
                    logits = m(xb)
                    with torch.no_grad():
                        tl = teacher(xb)
                    T = a.kd_T
                    loss = T * T * F.kl_div(F.log_softmax(logits / T, -1), F.softmax(tl / T, -1), reduction="batchmean")
                    if "match" in loss_mode:
                        loss = loss + sum(ly.last_match for ly in layers)
                else:
                    h = m.stem(xb)
                    for i in range(last + 1):
                        h = m.blocks[i](h)
                    loss = sum(ly.last_match for ly in layers)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                step += 1
                tot, n = tot + loss.item(), n + 1
            rec = dict(epoch=ep + 1, match_loss=tot / max(n, 1), time_s=time.time() - t0)
            for ly in layers:
                ly.match = False
            if val_dl is not None:
                rec["val_acc"] = predict(m, val_dl, dev)[0]
                if best is None or rec["val_acc"] > best:
                    best, best_ep = rec["val_acc"], ep + 1
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in m.state_dict().items()}
            for ly in layers:
                ly.match = True
            hist.append(rec)
            log(f"  CODE epoch {ep + 1}/{epochs} {loss_mode} loss {rec['match_loss']:.4f}"
                + (f" val acc {rec['val_acc']:.4f}" if "val_acc" in rec else "") + f" ({rec['time_s']:.0f} s)")
    finally:
        for ly in layers:
            ly.match = False
    if best_state is not None:
        m.load_state_dict(best_state)
    return hist, best_ep


def train_qat(m, dl, val_dl, epochs, opt, dev, aux, teacher, conv_idx, a, log=print, accum=1, target=None,
              patience=0):
    """Quantization-aware fine-tuning in fp32. Loss: cross-entropy + commitment losses (aux) + optional
    distillation from the original model (teacher): KL on temperature-softened class scores, and a relative
    squared error between the output of every converted block and the teacher's block. With val_dl, the
    weights of the epoch with the best validation accuracy are kept. Returns (validation history, best epoch)."""
    per_ep = max(1, len(dl) // accum)
    steps = epochs * per_ep if a.max_steps < 0 else min(a.max_steps, epochs * per_ep)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    fs, ft, hooks = {}, {}, []
    use_feat = teacher is not None and a.distill in ("logits+features", "features")
    use_logits = teacher is not None and a.distill in ("logits", "logits+features")
    scope = getattr(a, "feat_layers", "split")          # which block outputs are matched to the original model's
    feat_idx = (list(conv_idx) if scope == "split" else
                list(range(min(conv_idx), len(m.blocks))) if scope == "after" else list(range(len(m.blocks))))
    if use_feat:
        for i in feat_idx:
            hooks.append(m.blocks[i].register_forward_hook(lambda mod, inp, out, i=i: fs.__setitem__(i, out)))
            hooks.append(teacher.blocks[i].register_forward_hook(lambda mod, inp, out, i=i: ft.__setitem__(i, out)))
    params = [p for p in m.parameters() if p.requires_grad]
    hist, best, best_state, best_ep, step = [], None, None, 0, 0
    for ep in range(epochs):
        m.train()
        t0, tot, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for bi, (xb, yb) in enumerate(dl):
            if step >= steps:
                break
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            logits = m(xb)
            loss = F.cross_entropy(logits, yb) + aux()
            if teacher is not None:
                with torch.no_grad():
                    tl = teacher(xb)
                T = a.kd_T
                if use_logits:
                    loss = loss + a.kd_alpha * T * T * F.kl_div(F.log_softmax(logits / T, -1), F.softmax(tl / T, -1),
                                                                reduction="batchmean")
                if use_feat:                     # mean over the matched blocks of the relative squared error
                    loss = loss + a.feat_beta * sum(F.mse_loss(fs[i], ft[i]) / ft[i].pow(2).mean().clamp(min=1e-8)
                                                    for i in feat_idx) / len(feat_idx)
            (loss / accum).backward()
            tot, n = tot + loss.item(), n + 1
            if (bi + 1) % accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
        rec = dict(epoch=ep + 1, train_loss=tot / max(n, 1), time_s=time.time() - t0)
        if val_dl is not None:
            rec["val_acc"] = predict(m, val_dl, dev)[0]
            if best is None or rec["val_acc"] > best:
                best, best_ep = rec["val_acc"], ep + 1
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in m.state_dict().items()}
        hist.append(rec)
        log(f"  QAT epoch {ep + 1}/{epochs} loss {rec['train_loss']:.4f}"
            + (f" val acc {rec['val_acc']:.4f}" if "val_acc" in rec else "") + f" ({rec['time_s']:.0f} s)")
        if val_dl is not None and target is not None and rec["val_acc"] >= target:
            log(f"  validation accuracy {rec['val_acc']:.4f} reached the target {target:.4f}: next step")
            break
        if val_dl is not None and patience > 0 and ep + 1 - best_ep >= patience:
            log(f"  no improvement for {patience} epochs: next step")
            break
    for h in hooks:
        h.remove()
    if best_state is not None:
        m.load_state_dict(best_state)
    return hist, (best_ep if val_dl is not None else epochs)


@torch.no_grad()
def predict(m, dl, dev, amp=False, fwd=None):
    m.eval()
    ps, ys = [], []
    for xb, yb in dl:
        xb = xb.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = fwd(xb) if fwd is not None else m(xb)
        ps.append(out.float().argmax(-1).cpu())
        ys.append(yb)
    p, y = torch.cat(ps), torch.cat(ys)
    return float((p == y).float().mean()), p
