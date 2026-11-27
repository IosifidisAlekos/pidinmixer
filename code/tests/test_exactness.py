"""Exactness of PiDIn-Mixer: the split model, run from the codes, computes the same output as the converted model.

Small randomly initialized models (no downloads): MLP-Mixer-S/16 at 64 x 64 pixels (8 layers, 16 tokens, 512
channels) and a small TTM; 2 and 3 devices; codes of 8 bits (table on the receiving device) and of 24 bits (no
table: decoder and channel mixing on the receiving device), with the decoder MLP.
Run:  python code/tests/test_exactness.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pidinmixer.layer import calibrate, uses_table  # noqa: E402
from pidinmixer.mixer import Pipeline, convert_mixer, make_model  # noqa: E402


def small_mixer(seed=0):
    torch.manual_seed(seed)
    m, _, _ = make_model("mixer_s16_224", 10, pretrained=False, img=64)
    torch.nn.init.normal_(m.head.weight, std=0.5)          # timm initializes the head with zeros
    torch.nn.init.normal_(m.head.bias, std=0.1)
    return m.eval()


def give_mlp_weights(layers):
    """The decoder MLP starts at zero; give its last layer non-zero weights so that it changes the result."""
    g = torch.Generator().manual_seed(1)
    for ly in layers:
        net = ly.qr.dec_mlp.net
        net[-1].weight.data.copy_(0.05 * torch.randn(net[-1].weight.shape, generator=g))


def check_mixer(devices, d, n=48):
    m = small_mixer()
    x = torch.randn(n, 3, 64, 64)
    _, layers = convert_mixer(m, devices, d=d, L=4, learn_temp=True, enc_layers=1, dec_layers=2, hidden=64, b_max=16)
    calibrate(m, layers, [x])
    give_mlp_weights(layers)
    m.eval()
    with torch.no_grad():
        ref = m(x)
    pipe = Pipeline(m, devices).compile()
    out = pipe.run(x)
    msg = pipe.stage(0, x)
    table = uses_table(layers[0])
    assert msg.shape[:2] == (n, 16), msg.shape                   # one code (or its d levels) per token
    assert msg.dtype == (torch.int32 if table else torch.uint8), msg.dtype
    assert ref.std() > 0.1, "test model gives constant outputs"          # the outputs themselves are compared
    agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    close = ((out - ref).abs().max(-1).values < 1e-3).float().mean().item()
    return table, agree, close


def check_ttm(devices, d):
    from pidinmixer.ttm import Windows, Wrap, convert_ttm, evaluate, make_small_ttm, smoke_splits
    m = make_small_ttm(64, 16).eval()
    _, layers, _ = convert_ttm(m, devices, d=d, L=4, learn_temp=True, enc_layers=1, dec_layers=2, hidden=64)
    sp = smoke_splits(64, 16)
    tr, te = Windows(sp["train"], 64, 16, "cpu"), Windows(sp["test"], 64, 16, "cpu")
    w = Wrap(m)
    calibrate(w, layers, [x for x, _ in tr.random_batches(64, 2, torch.Generator().manual_seed(0))])
    give_mlp_weights(layers)
    r = evaluate(w, te, 256, layers)
    return uses_table(layers[0]), r["frac_series_differing"], r["max_abs_diff"]


if __name__ == "__main__":
    for devices in (2, 3):
        for d in (4, 12):                                  # 8 bits (table) and 24 bits (no table)
            table, a, c = check_mixer(devices, d)
            print(f"MLP-Mixer {devices} devices, {2 * d:2d} bits ({'table  ' if table else 'decoder'}): "
                  f"prediction agreement {a:.4f}, outputs within 1e-3 {c:.4f}")
            assert a >= 0.97 and c >= 0.97
    try:
        import tsfm_public  # noqa: F401
    except ImportError:
        print("granite-tsfm not installed: TTM checks skipped")
    else:
        for devices in (2, 3):
            for d in (4, 12):
                table, frac, mx = check_ttm(devices, d)
                print(f"TTM       {devices} devices, {2 * d:2d} bits ({'table  ' if table else 'decoder'}): "
                      f"series differing {frac:.4f}, largest difference {mx:.2e}")
                assert frac <= 0.03
    print("ok")
