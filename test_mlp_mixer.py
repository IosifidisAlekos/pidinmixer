"""Evaluate a trained PiDIn-MLP-Mixer.

1. Checks whether the dataset of the model (CIFAR-10 or CIFAR-100) is below data_root, and downloads it if not.
2. Loads the PiDIn-MLP-Mixer model file written by train_mlp_mixer.py.
3. Evaluates the split model on the test set, running device by device: the sending devices transmit only the codes
   (one code of b bits per token, or its d levels for codes longer than b_max bits), and the receiving devices read
   the output of the split layer from their table (or decode the rows and compute the channel mixing).
   For comparison it also evaluates the converted model in one piece; both give the same predictions.

Settings: the block below, or on the command line, e.g.  python test_mlp_mixer.py --model_file models/<file>.pt
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "code"))

SETTINGS = dict(
    model_file=os.path.join(HERE, "models", "pidin_mlp_mixer_cifar10_P2_b120_s0.pt"),
    data_root=os.path.join(HERE, "data"),      # the dataset is downloaded here if it is not already there
    device="auto",                # "auto" (GPU if available), "cuda", "cpu"
    eval_batch=128,
    workers=2,
)


def log(*x):
    print(*x, flush=True)


def main():
    import types

    import torch
    from pidinmixer.checkpoint import load_model
    from pidinmixer.data import ensure_cifar, test_loader
    from pidinmixer.mixer import Pipeline, convert_mixer, dims, make_model, message_bits
    from pidinmixer.settings import parse, resolve_device
    from pidinmixer.train import predict

    s = parse(SETTINGS, __doc__)
    dev = torch.device(resolve_device(s.device))
    cfg, sd, saved = load_model(s.model_file, "pidin-mlp-mixer")
    log(f"model: {s.model_file}")
    log(f"  {cfg['arch']} on {cfg['dataset']}, {cfg['devices']} devices, d = {cfg['d']}, L = {cfg['levels']} "
        f"({cfg['d'] * (cfg['levels'].bit_length() - 1)} bits per token), b_max = {cfg['b_max']}")
    ds = types.SimpleNamespace(dataset=cfg["dataset"], data_root=s.data_root, img=cfg["img"],
                               quick_test=cfg.get("quick_test", False), workers=0 if cfg.get("quick_test") else s.workers)
    if not ds.quick_test:
        ensure_cifar(s.data_root, cfg["dataset"], log=log)

    m, _, _ = make_model(cfg["arch"], cfg["num_classes"], pretrained=False, img=cfg["img"])
    convert_mixer(m, cfg["devices"], d=cfg["d"], L=cfg["levels"], learn_temp=cfg["learn_temp"],
                  enc_layers=cfg["enc_layers"], dec_layers=cfg["dec_layers"], hidden=cfg["mlp_hidden"],
                  splits=cfg["splits"], b_max=cfg["b_max"])
    m.load_state_dict(sd)
    m = m.to(dev).eval()
    te = test_loader(ds, cfg["mean"], cfg["std"], s.eval_batch)

    pipe = Pipeline(m, cfg["devices"], splits=cfg["splits"]).compile()
    acc_split, p_split = predict(m, te, dev, fwd=pipe.run)
    acc_conv, p_conv = predict(m, te, dev)
    S, C = dims(m)
    bits = message_bits("codes", S, C, pipe.n_codes)
    log(f"test accuracy of the split model (run device by device from the codes): {acc_split:.4f}")
    log(f"test accuracy of the converted model in one piece: {acc_conv:.4f} (same predictions for "
        f"{float((p_split == p_conv).float().mean()):.2%} of the test images)")
    log(f"transmitted per image and split point: {bits:,} bits ({S} tokens); FP32 activations: "
        f"{message_bits('fp32', S, C):,} bits; split points: {cfg['devices'] - 1}")
    for r in pipe.device_bytes():
        log(f"  device {r['device'] + 1}: layers {r['layers'][0] + 1}-{r['layers'][-1] + 1}, "
            f"weights {r['weight_bytes'] / 1e6:.1f} MB, split layers {r['split_layer_bytes'] / 1e6:.1f} MB")
    if "split_model_accuracy" in saved:
        log(f"accuracy reported at the end of training: {saved['split_model_accuracy']:.4f}")
    return dict(split_model_accuracy=acc_split, converted_accuracy=acc_conv)


if __name__ == "__main__":
    print(json.dumps(main()))
