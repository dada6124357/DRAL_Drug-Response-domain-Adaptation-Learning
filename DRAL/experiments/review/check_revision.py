"""Recalculate the bulk and single-cell metrics from included predictions, then redraw Fig. 2."""

from common import ROOT, cfg, np, pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from step10_evaluate import METHODS, VARIANTS
from step10_plot_fig2 import save_figure


def check_bulk(source):
    """Recompute Table S15D from five-run mean sensitivity scores on the bulk test lines."""
    bulk = pd.read_csv(source / "bulk_ensemble.csv.gz", float_precision="round_trip")
    expected = pd.read_csv(source / "bulk_auroc.csv", index_col="study")
    assert set(bulk.task) == set(cfg.TASKS)
    assert not bulk.duplicated(["task", "line_id"]).any()
    methods = ["SCAD", "SpaRx", "CSGDA", "scDEAL_all", "scDEAL_train"]
    rows = []
    for task, lines in bulk.groupby("task"):
        assert set(lines.truth) == {0, 1}
        values = {method: roc_auc_score(lines.truth, lines[method]) for method in methods}
        rows.append(dict(study=task.split("_")[0], test_lines=len(lines), **values))
    by_study = pd.DataFrame(rows).groupby("study").mean()
    pd.testing.assert_frame_equal(by_study, expected, check_dtype=False, atol=1e-10, rtol=0)
    print(f"Verified bulk test AUROCs across {len(by_study)} studies (Table S15D).")


def main():
    source = ROOT / "reference_tables"
    check_bulk(source)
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
