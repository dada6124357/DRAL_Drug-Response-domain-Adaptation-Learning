from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import config as cfg
import numpy as np
import pandas as pd
import torch
from benchmark import standardize

__all__ = [
    "cfg",
    "np",
    "pd",
    "torch",
    "ROOT",
    "CACHE",
    "RESULT",
    "DEVICE",
    "save",
    "scorepath",
    "arrays",
]
ROOT = Path(__file__).resolve().parent

torch.set_num_threads(2)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE = ROOT / "inputs"
RESULT = ROOT / "scores"


def scorepath(task, method, seed):
    return RESULT / method / task / f"seed_{seed}.npz"


def save(task, method, seed, ids, ev, ad, **stats):
    path = scorepath(task, method, seed)
    path.parent.mkdir(exist_ok=True, parents=True)
    ev, ad = np.asarray(ev).reshape(-1), np.asarray(ad).reshape(-1)
    assert len(ids) == len(ev) and np.isfinite(ev).all() and np.isfinite(ad).all()
    z, mean, sd = standardize(ev, ad)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, ids=ids, score=ev, zscore=z, mean=mean, sd=sd, seed=seed, **stats)
    tmp.replace(path)


def arrays(task, mask=None):
    acc = task.split("_")[0]
    src = np.load(CACHE / (acc + "_source.npz"))
    tgt = np.load(CACHE / (task + ".npz"))
    split = cfg.read(cfg.INPUTS / task / "split.json")
    assert np.array_equal(src["genes"], tgt["genes"])
    if mask is None:
        mask = slice(None)
    return dict(
        sx=src["x"][:, mask],
        sy=src["y"],
        tr=src["tr"],
        va=src["va"],
        genes=src["genes"][mask],
        x=tgt["x"][:, mask],
        ids=tgt["ids"],
        ad=np.array(split["target_adaptation"]),
        ev=np.array(split["target_evaluation"]),
    )
