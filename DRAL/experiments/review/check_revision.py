"""Recalculate the revised single-cell metrics from included predictions, then redraw Fig. 2."""

from common import ROOT, cfg, np, pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from step10_evaluate import METHODS, VARIANTS
from step11_plot_fig2 import save_figure


def main():
    source = ROOT / "reference_tables"
    cells = pd.read_csv(source / "ensemble_predictions.csv", float_precision="round_trip")
    keys = ["task", "cell_id"]
    original = pd.read_csv(cfg.PROJECT / "reference/benchmark/cell_predictions.csv")
    labels = original.loc[original.method == "DRAL"].set_index(keys, verify_integrity=True).truth
    observed = cells.set_index(keys, verify_integrity=True).truth
    pd.testing.assert_series_equal(observed.sort_index(), labels.sort_index())
    detail = pd.read_csv(source / "benchmark.csv").set_index(["task", "method"], verify_integrity=True)
    metrics = ["AUROC", "AP", "F1"]
    assert set(cells.task) == set(cfg.TASKS)
    assert len(detail) == len(cfg.TASKS) * len(METHODS + VARIANTS)
    for task, test in cells.groupby("task"):
        for method in METHODS + VARIANTS:
            scores = test[method]
            values = [
                roc_auc_score(test.truth, scores),
                average_precision_score(test.truth, scores),
                f1_score(test.truth, scores >= 0, zero_division=0),
            ]
            expected = detail.loc[(task, method), metrics].to_numpy(float)
            np.testing.assert_allclose(values, expected, atol=1e-10, rtol=0)
    print(f"Verified {len(detail)} AUROC, average precision and F1 triples on {len(cells)} cells.")
    save_figure(detail.reset_index(), ROOT / "figures/reference")
    print("Reproduced revised Fig. 2 in DRAL/experiments/review/figures/reference.")


if __name__ == "__main__":
    main()
