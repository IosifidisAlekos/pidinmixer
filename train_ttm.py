"""Train PiDIn-TTM (Tiny Time Mixers).

1. Downloads the pretrained TTM r2 (context 512, horizon 96, from the Hugging Face hub through granite-tsfm) and
   the dataset (ETTm1, ETTm2 or Weather), if not already there.
2. Fine-tunes the decoder and the forecast head of the pretrained model on the training windows, with the backbone
   frozen: the original model (skipped if original_checkpoint is given).
3. Converts it to PiDIn-TTM for P devices: the last mixing layer of every sending device is split between its
   patch-mixing and feature-mixing sublayers, and the sending device transmits one code of b = d log2(L) bits per
   patch row of every channel (plus the mean and standard deviation of the series). Step 1 trains only the code
   (original weights frozen); step 2 trains all parameters (MSE plus MSE to the original model's forecast).
4. Evaluates the split model run from the codes, and saves it to
   <out_dir>/pidin_ttm_<dataset>_P<devices>_b<bits>_s<seed>.pt (and a .json file with the results).

Settings: the block below, or on the command line, e.g.  python train_ttm.py --dataset weather --d 6
The defaults are the settings of our best TTM result (ETTm1, P = 2 devices, codes of 120 bits, d = 60, L = 4).
quick_test = True runs every step on a small random TTM and synthetic series, to check the installation.
"""
import copy
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "code"))

SETTINGS = dict(
    # data and output
    dataset="ettm1",              # "ettm1", "ettm2" or "weather"
    data_root=os.path.join(HERE, "data"),      # the dataset is downloaded to <data_root>/ttm if not already there
    out_dir=os.path.join(HERE, "models"),
    seed=0,
    device="auto",                # "auto" (GPU if available), "cuda", "cpu"
    # original model: pretrained TTM, decoder and forecast head fine-tuned (backbone frozen)
    model_path="ibm-granite/granite-timeseries-ttm-r2",
    context=512,                  # context length (time steps)
    horizon=96,                   # forecast horizon (time steps)
    original_checkpoint="",       # file of an already fine-tuned original model; "" = fine-tune it here
    orig_epochs=20,
    orig_lr=1e-3,                 # AdamW, cosine schedule
    orig_weight_decay=0.0,
    batch=512,                    # series (window, channel) per batch, all training steps
    steps_per_epoch=1000,         # at most this many batches per epoch
    eval_batch=2048,
    # split over devices (8 mixing layers: backbone, then decoder)
    devices=2,                    # number of devices P
    splits="",                    # split after these mixing layers, e.g. "3,5"; "" = balanced (P=2: after layer 4;
                                  # P=3: after layers 3 and 5)
    # codes
    d=60,                         # projected dimensions per patch row
    levels=4,                     # levels per dimension L; bits per row b = d log2(L) (here 120)
    b_max=16,                     # codes of up to b_max bits: table on the receiving device; longer codes: decoder
    enc_layers=1,                 # encoder on the sending device: 1 = linear projection
    dec_layers=2,                 # decoder: linear map plus an MLP (absorbed by the table for b <= b_max)
    mlp_hidden=768,               # hidden width of the decoder MLP
    calib_batches=8,              # training batches used to initialize the projection (principal components)
    # step 1: only the code is trained, the original weights frozen
    step1_epochs=40,
    step1_lr=1e-3,
    step1_loss="match+logits",    # "match" (split layers' outputs), "logits" (original forecast) or both
    # step 2: all parameters are trained (MSE + kd_weight x MSE to the original model's forecast)
    step2_epochs=40,
    step2_lr_original=1e-4,       # learning rate of the weights of the original model
    step2_lr_code=1e-4,           # learning rate of the encoding parameters
    temp_lr=1e-2,                 # learning rate of the learned temperatures (both steps)
    kd_weight=1.0,
    quick_test=False,             # True: small random TTM and synthetic series, 1 epoch per step
)


def log(*x):
    print(*x, flush=True)


def main():
    import torch
    from pidinmixer.checkpoint import load_model, save_model
    from pidinmixer.layer import calibrate
    from pidinmixer.settings import parse, parse_splits, resolve_device
    from pidinmixer.ttm import (CHANNELS, Windows, Wrap, boundary_messages, convert_ttm, ensure_ttm_data, evaluate,
                                layer_shapes, load_splits, make_small_ttm, make_ttm, smoke_splits, train_code_ttm,
                                train_ttm, uses_scaling)

    s = parse(SETTINGS, __doc__)
    s.device = resolve_device(s.device)
    if s.quick_test:
        s.context, s.horizon = 64, 16
        s.orig_epochs = s.step1_epochs = s.step2_epochs = 1
        s.batch, s.steps_per_epoch, s.eval_batch, s.calib_batches, s.mlp_hidden = 64, 3, 256, 2, 64
    splits = parse_splits(s.splits)
    if splits:
        s.devices = len(splits) + 1
    if s.levels & (s.levels - 1):
        raise ValueError("levels must be a power of two")
    bits = s.d * (s.levels.bit_length() - 1)
    tag = f"{s.dataset}_P{s.devices}_b{bits}_s{s.seed}" + ("_quicktest" if s.quick_test else "")
    os.makedirs(s.out_dir, exist_ok=True)
    log("settings:", json.dumps(vars(s), indent=1))
    torch.manual_seed(s.seed)
    dev = torch.device(s.device)
    t0 = time.time()

    # ---- 1. data and pretrained model
    if s.quick_test:
        sp, m = smoke_splits(s.context, s.horizon), make_small_ttm(s.context, s.horizon)
    else:
        ensure_ttm_data(s.data_root, s.dataset, log=log)
        sp, m = load_splits(s.data_root, s.dataset, s.context), make_ttm(s.model_path, s.context, s.horizon)
    tr, va, te = [Windows(sp[k], s.context, s.horizon, dev) for k in ("train", "val", "test")]
    ttm_config = m.config.to_dict()
    w = Wrap(m.to(dev))

    # ---- 2. original model: decoder and forecast head fine-tuned, backbone frozen
    if s.original_checkpoint:
        _, sd, _ = load_model(s.original_checkpoint)
        m.load_state_dict(sd)
        log(f"original model loaded from {s.original_checkpoint}")
    else:
        for p in m.backbone.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in w.parameters() if p.requires_grad], lr=s.orig_lr,
                                weight_decay=s.orig_weight_decay)
        log(f"fine-tuning the decoder and head of the pretrained TTM on {s.dataset} for {s.orig_epochs} epochs")
        hist, best_ep, best = train_ttm(w, tr, va, s.orig_epochs, opt, s.batch, s.steps_per_epoch, s.seed,
                                        patience=0, log=log)
        r0 = evaluate(w, te, s.eval_batch)
        path0 = os.path.join(s.out_dir, f"original_ttm_{s.dataset}_s{s.seed}"
                             + ("_quicktest" if s.quick_test else "") + ".pt")
        save_model(path0, "ttm-original", dict(ttm_config=ttm_config, dataset=s.dataset, context=s.context,
                                               horizon=s.horizon, seed=s.seed, quick_test=s.quick_test),
                   m.state_dict(), dict(test=r0, best_epoch=best_ep, best_val_mse=best, history=hist))
        log(f"original model: test MSE {r0['mse']:.4f} (best epoch {best_ep}); saved to {path0}")

    # ---- 3. conversion to PiDIn-TTM
    for p in m.parameters():
        p.requires_grad_(True)
    orig = evaluate(w, te, s.eval_batch)
    teacher = Wrap(copy.deepcopy(m)).eval()                 # the original model, for distillation
    for p in teacher.parameters():
        p.requires_grad_(False)
    shapes = layer_shapes(m)
    rg, layers, idx = convert_ttm(m, s.devices, d=s.d, L=s.levels, learn_temp=True, enc_layers=s.enc_layers,
                                  dec_layers=s.dec_layers, hidden=s.mlp_hidden, splits=splits, b_max=s.b_max)
    log(f"PiDIn-TTM: {s.devices} devices, mixing layers {[(a + 1, b) for a, b in rg]} (1-based, inclusive), split "
        f"layers {[i + 1 for i in idx]}, {bits} bits per patch row "
        f"({'table' if bits <= s.b_max else 'decoder'} on the receiving device)")
    gen = torch.Generator().manual_seed(s.seed)
    calib = [x for x, _ in tr.random_batches(s.batch, s.calib_batches, gen)]
    calibrate(w, layers, calib, gen=gen)
    after_cal = evaluate(w, te, s.eval_batch)["mse"]
    temp = [p for n, p in w.named_parameters() if n.split(".")[-1] == "log_tau"]
    new = [p for n, p in w.named_parameters() if n.split(".")[-1] != "log_tau" and ".qr." in n]
    ids = {id(p) for p in new + temp}

    # step 1: only the code
    for p in w.parameters():
        p.requires_grad_(False)
    for p in new + temp:
        p.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": new, "lr": s.step1_lr}, {"params": temp, "lr": s.temp_lr}], weight_decay=0.0)
    log(f"step 1: {s.step1_epochs} epochs, code only, loss {s.step1_loss}")
    hist1, best1, _ = train_code_ttm(w, tr, va, s.step1_epochs, opt, s.batch, s.steps_per_epoch, s.seed, layers,
                                     teacher=teacher, loss_mode=s.step1_loss, log=log)
    mse1 = evaluate(w, te, s.eval_batch)["mse"]
    log(f"after step 1: test MSE {mse1:.4f}")

    # step 2: all parameters
    for p in w.parameters():
        p.requires_grad_(True)
    old = [p for p in w.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": old, "lr": s.step2_lr_original}, {"params": new, "lr": s.step2_lr_code},
                             {"params": temp, "lr": s.temp_lr}], weight_decay=0.0)
    log(f"step 2: {s.step2_epochs} epochs, all parameters, MSE + MSE to the original forecast")
    hist2, best2, _ = train_ttm(w, tr, va, s.step2_epochs, opt, s.batch, s.steps_per_epoch, s.seed,
                                aux=lambda: 0.0, teacher=teacher, kd=s.kd_weight, feat=0.0, patience=0, log=log)

    # ---- 4. evaluation: converted model, and the split model run from the codes
    r = evaluate(w, te, s.eval_batch, layers)
    n_codes = layers[0].qr.K
    sc = uses_scaling(m)
    res = dict(original_test=orig, mse_after_calibration=after_cal, mse_after_step1=mse1, test=r,
               relative_mse_change=r["pipeline_mse"] / orig["mse"] - 1, bits_per_token=bits,
               split_points_codes=boundary_messages(shapes, idx, "codes", n_codes, sc),
               split_points_fp32=boundary_messages(shapes, idx, "fp32", side=sc),
               channels=CHANNELS.get(s.dataset), step1_best_epoch=best1, step2_best_epoch=best2,
               step1_history=hist1, step2_history=hist2, time_s=time.time() - t0)
    config = dict(ttm_config=ttm_config, dataset=s.dataset, context=s.context, horizon=s.horizon, seed=s.seed,
                  devices=s.devices, splits=splits, d=s.d, levels=s.levels, b_max=s.b_max, enc_layers=s.enc_layers,
                  dec_layers=s.dec_layers, mlp_hidden=s.mlp_hidden, learn_temp=True, quick_test=s.quick_test,
                  settings=vars(s))
    path = os.path.join(s.out_dir, f"pidin_ttm_{tag}.pt")
    save_model(path, "pidin-ttm", config, m.state_dict(), res)
    with open(path[:-3] + ".json", "w") as f:
        json.dump(dict(config=config, results=res), f, indent=1)
    cb = sum(x["bits"] for x in res["split_points_codes"])
    fb = sum(x["bits"] for x in res["split_points_fp32"])
    log(f"original model: test MSE {orig['mse']:.4f}")
    log(f"PiDIn-TTM ({s.devices} devices, {bits} bits per patch row): test MSE {r['pipeline_mse']:.4f} "
        f"({res['relative_mse_change']:+.1%}; split model run from codes; converted model {r['mse']:.4f})")
    log(f"transmitted per channel of one series over all split points: {cb:,} bits instead of {fb:,} bits of FP32 "
        f"activations (both including the series' mean and standard deviation)")
    log(f"saved to {path}")


if __name__ == "__main__":
    main()
