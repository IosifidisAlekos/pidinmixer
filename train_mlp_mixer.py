"""Train PiDIn-MLP-Mixer.

1. Downloads the pretrained MLP-Mixer-B/16 (timm) and the dataset (CIFAR-10 or CIFAR-100), if not already there.
2. Fine-tunes the pretrained model on the dataset: the original model (skipped if original_checkpoint is given).
3. Converts it to PiDIn-MLP-Mixer for P devices: the last layer of every sending device is split between its
   token-mixing and channel-mixing sublayers, and the sending device transmits one code of b = d log2(L) bits per
   token. Step 1 trains only the code (original weights frozen); step 2 trains all parameters (cross-entropy plus
   distillation from the original model).
4. Evaluates the split model running device by device from the codes, and saves it to
   <out_dir>/pidin_mlp_mixer_<dataset>_P<devices>_b<bits>_s<seed>.pt (and a .json file with the results).

Settings: the block below. Every setting can also be given on the command line, e.g.
    python train_mlp_mixer.py --dataset cifar100 --d 6
The defaults are the settings of our best CIFAR-10 result: P = 2 devices, codes of 120 bits per token (d = 60,
L = 4); with d = 6 (12 bits) the receiving device reads the output of the split layer from a table.
quick_test = True runs every step on a small random model and random data, to check the installation.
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
    dataset="cifar10",            # "cifar10" or "cifar100"
    data_root=os.path.join(HERE, "data"),      # the dataset is downloaded here if it is not already there
    out_dir=os.path.join(HERE, "models"),      # original and PiDIn-MLP-Mixer models are saved here
    seed=0,
    device="auto",                # "auto" (GPU if available), "cuda", "cuda:1", "cpu"
    workers=2,                    # data-loading processes
    # original model: the pretrained MLP-Mixer-B/16 fine-tuned on the dataset
    arch="mixer_b16_224",         # timm model name (12 layers, 196 tokens, 768 channels)
    original_checkpoint="",       # file of an already fine-tuned original model; "" = fine-tune it here
    orig_epochs=40,
    orig_lr=0.01,                 # SGD with momentum, warm-up and cosine schedule, mixed precision
    orig_momentum=0.9,
    orig_weight_decay=0.0,
    orig_batch=128,
    val_fraction=0.1,             # part of the training images held out for validation (best epoch kept)
    # split over devices
    devices=2,                    # number of devices P
    splits="",                    # split after these layers, e.g. "4,8"; "" = balanced (P=2: after layer 6;
                                  # P=3: after layers 4 and 8)
    # codes
    d=60,                         # projected dimensions per token
    levels=4,                     # levels per dimension L; bits per token b = d log2(L) (here 120)
    b_max=16,                     # codes of up to b_max bits: table on the receiving device; longer codes: the
                                  # receiving device decodes every row and computes the channel mixing
    enc_layers=1,                 # encoder on the sending device: 1 = linear projection
    dec_layers=2,                 # decoder: linear map plus an MLP (absorbed by the table for b <= b_max)
    mlp_hidden=768,               # hidden width of the decoder MLP
    calib_batches=8,              # training batches used to initialize the projection (principal components)
    # step 1: only the code is trained, the original weights frozen
    step1_epochs=40,
    step1_lr=1e-3,                # learning rate of the encoding parameters
    step1_loss="match+logits",    # "match", "logits" or "match+logits"
    # step 2: all parameters are trained
    step2_epochs=40,
    step2_lr_original=5e-5,       # learning rate of the weights of the original model
    step2_lr_code=1e-4,           # learning rate of the encoding parameters
    temp_lr=1e-2,                 # learning rate of the learned temperatures (both steps)
    batch=32,                     # batch size of both steps (AdamW without weight decay, cosine schedule)
    eval_batch=128,
    kd_temperature=2.0,           # temperature of the distillation loss
    quick_test=False,             # True: small random model and data, 1 epoch per step (checks the code)
)


def log(*x):
    print(*x, flush=True)


def main():
    import torch
    from pidinmixer.checkpoint import save_model, load_model
    from pidinmixer.data import NUM_CLASSES, ensure_cifar, loaders
    from pidinmixer.layer import calibrate
    from pidinmixer.mixer import Pipeline, convert_mixer, dims, make_model, message_bits, split_layer_indices
    from pidinmixer.settings import parse, parse_splits, resolve_device
    from pidinmixer.train import predict, train, train_code, train_qat

    s = parse(SETTINGS, __doc__)
    s.device = resolve_device(s.device)
    s.img, s.max_steps = 224, -1
    if s.quick_test:
        s.arch, s.img, s.max_steps = "mixer_s16_224", 64, 3
        s.orig_epochs = s.step1_epochs = s.step2_epochs = 1
        s.orig_batch, s.batch, s.eval_batch, s.calib_batches, s.workers, s.mlp_hidden = 16, 8, 16, 2, 0, 64
    splits = parse_splits(s.splits)
    if splits:
        s.devices = len(splits) + 1
    bits = s.d * (s.levels.bit_length() - 1) if s.levels & (s.levels - 1) == 0 else None
    if bits is None:
        raise ValueError("levels must be a power of two")
    tag = f"{s.dataset}_P{s.devices}_b{bits}_s{s.seed}" + ("_quicktest" if s.quick_test else "")
    os.makedirs(s.out_dir, exist_ok=True)
    log("settings:", json.dumps(vars(s), indent=1))
    torch.manual_seed(s.seed)
    dev = torch.device(s.device)
    if not s.quick_test:
        ensure_cifar(s.data_root, s.dataset, log=log)
    t0 = time.time()

    # ---- 1-2. original model: pretrained MLP-Mixer fine-tuned on the dataset
    m, mean, std = make_model(s.arch, NUM_CLASSES[s.dataset], pretrained=not s.quick_test, img=s.img)
    orig_path = os.path.join(s.out_dir, f"original_mlp_mixer_{s.dataset}_s{s.seed}"
                             + ("_quicktest" if s.quick_test else "") + ".pt")
    m = m.to(dev)
    if s.original_checkpoint:
        _, sd, _ = load_model(s.original_checkpoint)
        m.load_state_dict(sd)
        log(f"original model loaded from {s.original_checkpoint}")
    else:
        tr, te, va = loaders(s, mean, std, s.orig_batch, s.eval_batch, s.val_fraction)
        opt = torch.optim.SGD(m.parameters(), lr=s.orig_lr, momentum=s.orig_momentum, weight_decay=s.orig_weight_decay)
        log(f"fine-tuning the pretrained {s.arch} on {s.dataset} for {s.orig_epochs} epochs")
        hist, best = train(m, tr, s.orig_epochs, opt, dev, amp=dev.type == "cuda", max_steps=s.max_steps, log=log,
                           val_dl=va)
        acc, _ = predict(m, te, dev)
        save_model(orig_path, "mlp-mixer-original",
                   dict(arch=s.arch, num_classes=NUM_CLASSES[s.dataset], img=s.img, dataset=s.dataset, seed=s.seed,
                        mean=list(mean), std=list(std), quick_test=s.quick_test),
                   m.state_dict(), dict(test_accuracy=acc, best_epoch=best, history=hist))
        log(f"original model: test accuracy {acc:.4f} (best epoch {best}); saved to {orig_path}")

    # ---- 3. conversion to PiDIn-MLP-Mixer
    teacher = copy.deepcopy(m).eval()                       # the original model, for distillation
    for p in teacher.parameters():
        p.requires_grad_(False)
    tr, te = loaders(s, mean, std, s.orig_batch, s.eval_batch)
    acc0, _ = predict(m, te, dev)
    ranges, layers = convert_mixer(m, s.devices, d=s.d, L=s.levels, learn_temp=True, enc_layers=s.enc_layers,
                                   dec_layers=s.dec_layers, hidden=s.mlp_hidden, splits=splits, b_max=s.b_max)
    m = m.to(dev)
    split_idx = split_layer_indices(ranges)
    log(f"PiDIn-MLP-Mixer: {s.devices} devices, layers {[(a + 1, b) for a, b in ranges]} (1-based, inclusive), "
        f"split layers {[i + 1 for i in split_idx]}, {bits} bits per token "
        f"({'table' if bits <= s.b_max else 'decoder'} on the receiving device)")
    calib = []
    for xb, _ in tr:
        calib.append(xb.to(dev))
        if len(calib) >= s.calib_batches:
            break
    calibrate(m, layers, calib, gen=torch.Generator().manual_seed(s.seed))
    acc_cal, _ = predict(m, te, dev)
    trq, te, vaq = loaders(s, mean, std, s.batch, s.eval_batch, s.val_fraction)
    temp = [p for n, p in m.named_parameters() if n.split(".")[-1] == "log_tau"]
    new = [p for n, p in m.named_parameters() if n.split(".")[-1] != "log_tau" and ".qr." in n]
    ids = {id(p) for p in new + temp}
    a = argparse_like(max_steps=s.max_steps, kd_T=s.kd_temperature, kd_alpha=1.0, distill="logits",
                      feat_layers="split", feat_beta=0.0)

    # step 1: only the code
    for p in m.parameters():
        p.requires_grad_(False)
    for p in new + temp:
        p.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": new, "lr": s.step1_lr}, {"params": temp, "lr": s.temp_lr}], weight_decay=0.0)
    log(f"step 1: {s.step1_epochs} epochs, code only, loss {s.step1_loss}")
    hist1, best1 = train_code(m, trq, vaq, s.step1_epochs, opt, dev, layers, a, log=log, teacher=teacher,
                              loss_mode=s.step1_loss)
    acc1, _ = predict(m, te, dev)
    log(f"after step 1: test accuracy {acc1:.4f}")

    # step 2: all parameters
    for p in m.parameters():
        p.requires_grad_(True)
    old = [p for p in m.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": new, "lr": s.step2_lr_code}, {"params": old, "lr": s.step2_lr_original},
                             {"params": temp, "lr": s.temp_lr}], weight_decay=0.0)
    log(f"step 2: {s.step2_epochs} epochs, all parameters, cross-entropy + distillation")
    hist2, best2 = train_qat(m, trq, vaq, s.step2_epochs, opt, dev, lambda: 0.0, teacher, split_idx, a, log=log)

    # ---- 4. evaluation: converted model, and the split model run device by device from the codes
    acc_conv, p_conv = predict(m, te, dev)
    pipe = Pipeline(m, s.devices, splits=splits).compile()
    acc_split, p_split = predict(m, te, dev, fwd=pipe.run)
    S, C = dims(m)
    res = dict(original_accuracy=acc0, accuracy_after_calibration=acc_cal, accuracy_after_step1=acc1,
               converted_accuracy=acc_conv, split_model_accuracy=acc_split,
               agreement_split_vs_converted=float((p_split == p_conv).float().mean()),
               bits_per_token=bits, bits_per_split_point=message_bits("codes", S, C, pipe.n_codes),
               fp32_bits_per_split_point=message_bits("fp32", S, C), split_points=s.devices - 1,
               device_bytes=pipe.device_bytes(), step1_best_epoch=best1, step2_best_epoch=best2,
               step1_history=hist1, step2_history=hist2, time_s=time.time() - t0)
    config = dict(arch=s.arch, num_classes=NUM_CLASSES[s.dataset], img=s.img, dataset=s.dataset, seed=s.seed,
                  mean=list(mean), std=list(std), devices=s.devices, splits=splits, d=s.d, levels=s.levels,
                  b_max=s.b_max, enc_layers=s.enc_layers, dec_layers=s.dec_layers, mlp_hidden=s.mlp_hidden,
                  learn_temp=True, quick_test=s.quick_test, settings=vars(s))
    path = os.path.join(s.out_dir, f"pidin_mlp_mixer_{tag}.pt")
    save_model(path, "pidin-mlp-mixer", config, m.state_dict(), res)
    with open(path[:-3] + ".json", "w") as f:
        json.dump(dict(config=config, results=res), f, indent=1)
    log(f"original model: test accuracy {acc0:.4f}")
    log(f"PiDIn-MLP-Mixer ({s.devices} devices, {bits} bits per token): test accuracy {acc_split:.4f} "
        f"(split model run from codes; converted model {acc_conv:.4f}, same predictions for "
        f"{res['agreement_split_vs_converted']:.2%} of the images)")
    log(f"transmitted per image and split point: {res['bits_per_split_point']:,} bits instead of "
        f"{res['fp32_bits_per_split_point']:,} bits of FP32 activations")
    log(f"saved to {path}")


def argparse_like(**kw):
    import types
    return types.SimpleNamespace(**kw)


if __name__ == "__main__":
    main()
