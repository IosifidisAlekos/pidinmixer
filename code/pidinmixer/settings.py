"""The settings block at the beginning of every script becomes a set of command-line options with the same names,
so that a setting can be changed either in the file or on the command line, e.g. --dataset cifar100 --d 6."""
import argparse
import types


def _bool(v):
    if v.lower() in ("1", "true", "yes", "y"):
        return True
    if v.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, not {v!r}")


def parse(defaults, description=""):
    """defaults: dict name -> default value. Returns a namespace with every setting, command-line values applied."""
    p = argparse.ArgumentParser(description=description)
    for k, v in defaults.items():
        t = _bool if isinstance(v, bool) else type(v) if v is not None else str
        p.add_argument(f"--{k}", type=t, default=v, metavar=type(v).__name__ if v is not None else "str")
    return types.SimpleNamespace(**vars(p.parse_args()))


def resolve_device(name):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def parse_splits(text):
    """'4,8' -> [4, 8] (split after layers 4 and 8); '' -> None (balanced split)."""
    return [int(x) for x in text.split(",")] if text else None
