"""Model files of PiDIn-Mixer: a dict with the format name, the settings needed to rebuild the model, its weights
(state_dict) and its results. Written atomically (a temporary file, then a rename)."""
import os

import torch


def save_model(path, fmt, config, state_dict, results=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    obj = dict(format=fmt, config=config, results=results or {},
               state_dict={k: v.detach().cpu() for k, v in state_dict.items()})
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_model(path, fmt=None):
    """Returns (config, state_dict, results). A plain state_dict (e.g. an original model saved by our experiment
    scripts) is returned as (None, state_dict, {})."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj and "format" in obj:
        if fmt is not None and obj["format"] != fmt:
            raise ValueError(f"{path} holds a {obj['format']!r} model, not {fmt!r}")
        return obj["config"], obj["state_dict"], obj.get("results", {})
    return None, obj, {}
