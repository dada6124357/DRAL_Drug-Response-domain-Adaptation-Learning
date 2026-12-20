"""Verify the weighted CSA-GSL matrices saved in Step 04."""

import json

from scipy import sparse

from common import ROOT, cfg, np, pd
from step04_csa import GRAPH, SPLITS


def inspect_graph(folder, name, genes, state):
    matrix = sparse.load_npz(folder / (name + ".npz")).tocsr()
    n = state["n"]
    assert matrix.shape == (n, n)
    assert np.isfinite(matrix.data).all()
    assert (matrix.data >= 0).all() and (matrix.data <= 1).all()
    assert np.max(np.abs((matrix - matrix.T).data), initial=0) < 1e-6
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    degree = matrix.getnnz(axis=1)
    assert matrix.nnz == state["edges"]
    assert (degree == 0).sum() == state["isolated"]
    return dict(task=folder.name, split=name, n=n, genes=genes, states=8,
                edges=matrix.nnz, isolated=(degree == 0).sum(),
                density=matrix.nnz / (n * (n - 1)),
                minimum=degree.min(), median=np.median(degree), maximum=degree.max(),
                checkpoint=state["checkpoint"], state_accuracy=state["validation_accuracy"])


def main():
    rows = []
    for task in cfg.TASKS:
        folder = GRAPH / task
        stats = json.loads((folder / "complete.json").read_text())
        with np.load(folder / "features.npz") as features:
            assert len(features["states"]) == 8
            for name in SPLITS:
                rows.append(inspect_graph(folder, name, len(features["genes"]), stats[name]))
    df = pd.DataFrame(rows)
    (ROOT / "tables").mkdir(exist_ok=True)
    df.to_csv(ROOT / "tables/graph_check.csv", index=False)
    print(df.groupby("split").agg({"isolated": "sum", "minimum": "min", "density": "median"}))


if __name__ == "__main__":
    main()
