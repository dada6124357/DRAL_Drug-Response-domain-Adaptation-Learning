"""Compute SpaRx graphs with Seurat. Fit feature selection on adaptation cells only."""

import os
import shutil
import subprocess
from common import ROOT, CACHE, cfg, np, arrays

OUT = CACHE / "sparx"
RSCRIPT = os.getenv("RSCRIPT") or shutil.which("Rscript")


def mnn(counts, folder=OUT):
    if not RSCRIPT:
        raise RuntimeError("Install R and Seurat, then add Rscript to PATH or set RSCRIPT to its executable.")
    path = folder / "matrix.bin"
    edges = folder / "anchors.csv"
    with path.open("wb") as f:
        np.asarray(counts.shape, dtype="<i4").tofile(f)
        np.asarray(counts, dtype="<f4", order="C").tofile(f)
    proc = subprocess.run(
        [RSCRIPT, "--vanilla", str(ROOT / "sparx_anchors.R"), str(path), str(edges)],
        capture_output=True,
        env=dict(os.environ, LANGUAGE="en", LC_ALL="C", OPENBLAS_NUM_THREADS="2"),
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
    indices = np.loadtxt(edges, delimiter=",", dtype=np.int64).T
    path.unlink()
    edges.unlink()
    return indices


def prepare(task):
    d = arrays(task)
    tr = d["tr"]
    x = d["x"][d["ad"]]
    source = d["sx"][tr]
    keep = (source.std(0) > 0) & (x.std(0) > 0)
    ix = np.flatnonzero(keep)
    selected = ix[np.argsort(-x[:, ix].var(0), kind="stable")[:2000]]
    result = {"ids": d["ids"][d["ev"]], "y": d["sy"][tr], "genes": d["genes"][selected]}
    for name, counts in [
        ("src", np.exp2(source[:, selected]) - 1),
        ("ad", np.expm1(x[:, selected])),
        ("ev", np.expm1(d["x"][d["ev"]][:, selected])),
    ]:
        result[name] = np.log1p(counts * 1e4 / np.maximum(counts.sum(1, keepdims=True), 1e-8))
        result[name + "_edges"] = mnn(counts)
        print(task, name, result[name + "_edges"].shape, flush=True)
    path = OUT / (task + ".npz")
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **result)
    tmp.replace(path)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for task in cfg.TASKS:
        if not (OUT / (task + ".npz")).exists():
            prepare(task)
