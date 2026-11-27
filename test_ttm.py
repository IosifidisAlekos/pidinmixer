"""Evaluate a trained PiDIn-TTM.

1. Checks whether the dataset of the model (ETTm1, ETTm2 or Weather) is below data_root, and downloads it if not.
2. Loads the PiDIn-TTM model file written by train_ttm.py (the TTM is rebuilt from the configuration saved in the
   file; nothing else is downloaded).
3. Evaluates the split model on the test windows: every split layer encodes its input as the sending device does
   (one code per patch row of every channel, or its d levels for codes longer than b_max bits) and decodes the
   message as the receiving device does. For comparison it also evaluates the converted model without the split.

Settings: the block below, or on the command line, e.g.  python test_ttm.py --model_file models/<file>.pt
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "code"))

SETTINGS = dict(
    model_file=os.path.join(HERE, "models", "pidin_ttm_ettm1_P2_b120_s0.pt"),
    data_root=os.path.join(HERE, "data"),      # the dataset is downloaded to <data_root>/ttm if not already there
    device="auto",                # "auto" (GPU if available), "cuda", "cpu"
    eval_batch=2048,
)


def log(*x):
    print(*x, flush=True)


def main():
    import torch
    from pidinmixer.checkpoint import load_model
    from pidinmixer.settings import parse, resolve_device
    from pidinmixer.ttm import (Windows, Wrap, boundary_messages, convert_ttm, ensure_ttm_data, evaluate,
                                layer_shapes, load_splits, make_ttm_from_config, smoke_splits, uses_scaling)

    s = parse(SETTINGS, __doc__)
    dev = torch.device(resolve_device(s.device))
    cfg, sd, saved = load_model(s.model_file, "pidin-ttm")
    bits = cfg["d"] * (cfg["levels"].bit_length() - 1)
    log(f"model: {s.model_file}")
    log(f"  TTM (context {cfg['context']}, horizon {cfg['horizon']}) on {cfg['dataset']}, {cfg['devices']} devices, "
        f"d = {cfg['d']}, L = {cfg['levels']} ({bits} bits per patch row), b_max = {cfg['b_max']}")
    if cfg.get("quick_test"):
        sp = smoke_splits(cfg["context"], cfg["horizon"])
    else:
        ensure_ttm_data(s.data_root, cfg["dataset"], log=log)
        sp = load_splits(s.data_root, cfg["dataset"], cfg["context"])
    te = Windows(sp["test"], cfg["context"], cfg["horizon"], dev)

    m = make_ttm_from_config(cfg["ttm_config"])
    shapes = layer_shapes(m)
    _, layers, idx = convert_ttm(m, cfg["devices"], d=cfg["d"], L=cfg["levels"], learn_temp=cfg["learn_temp"],
                                 enc_layers=cfg["enc_layers"], dec_layers=cfg["dec_layers"], hidden=cfg["mlp_hidden"],
                                 splits=cfg["splits"], b_max=cfg["b_max"])
    m.load_state_dict(sd)
    w = Wrap(m.to(dev)).eval()
    r = evaluate(w, te, s.eval_batch, layers)
    sc = uses_scaling(m)
    codes = boundary_messages(shapes, idx, "codes", layers[0].qr.K, sc)
    fp32 = boundary_messages(shapes, idx, "fp32", side=sc)
    log(f"test MSE of the split model (run from the codes): {r['pipeline_mse']:.4f}, MAE {r['pipeline_mae']:.4f}")
    log(f"test MSE of the converted model without the split: {r['mse']:.4f} (forecasts differing by more than 1e-4: "
        f"{r['frac_series_differing']:.2%} of the series)")
    for c, f in zip(codes, fp32):
        log(f"  split after mixing layer {c['split_after_layer']} ({c['patches']} patches x {c['features']} "
            f"features): {c['bits']:,} bits per channel instead of {f['bits']:,} bits of FP32 activations")
    if "test" in saved:
        log(f"test MSE reported at the end of training: {saved['test']['pipeline_mse']:.4f}")
    return dict(split_model_mse=r["pipeline_mse"], converted_mse=r["mse"])


if __name__ == "__main__":
    print(json.dumps(main()))
