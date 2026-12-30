"""Check the published ensemble scores without fitting models or downloading inputs."""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from step11_hallmark_enrichment import N_QUERY, bh_fdr
from config import N_GENES, PROJECT, SECTIONS, TASKS, require
from step09_compare_models import METHODS as CELL_METHODS
from step16_evaluate_spatial import METHODS, PATIENTS, bootstrap_mean_ci
from step17_spatial_biology import regional_tables

REF = PROJECT / "reference"


def check_cells():
    directory = REF / "benchmark"
    cells = pd.read_csv(directory / "cell_predictions.csv", float_precision="round_trip")
    detail = pd.read_csv(directory / "task_metrics.csv").set_index(["task", "method"], verify_integrity=True)
    keys = {(task, method) for task in TASKS for method in CELL_METHODS}
    require(set(detail.index) == keys and len(cells) == 13608, "Incomplete benchmark")
    require(not cells.duplicated(["method", "task", "cell_id"]).any(), "Duplicate evaluation cell")
    groups = cells.groupby(["task", "method"])
    require(set(groups.groups) == keys, "Incomplete cell predictions")
    matched = cells.groupby(["task", "cell_id"]).truth
    require(matched.size().eq(len(CELL_METHODS)).all() and matched.nunique().eq(1).all(),
            "Evaluation populations or labels differ between methods")
    for key, block in groups:
        expected = detail.loc[key]
        require(len(block) == expected.n_eval, str(key))
        y = block.truth
        pred = block.score.ge(0)
        np.testing.assert_array_equal(block.predicted, pred)
        observed = [roc_auc_score(y, block.score), average_precision_score(y, block.score), f1_score(y, pred)]
        np.testing.assert_allclose(observed, expected[["AUROC", "AP", "F1"]].astype(float), atol=1e-10, rtol=0)
    summary = pd.read_csv(directory / "summary.csv").set_index(["accession", "method"], verify_integrity=True)
    means = detail.reset_index().groupby(["accession", "method"])[["AUROC", "AP", "F1"]].mean()
    require(len(summary) == len(means) == 16, "Incomplete study summaries")
    np.testing.assert_allclose(means, summary.loc[means.index, means.columns], atol=1e-10, rtol=0)
    print("Confirmed 44 task-method results and 16 study-method means.")


def check_hallmark():
    """Verify the gene counts, enrichment probabilities and plotted terms in Table S8."""
    biology = REF / "biology"
    ranks = pd.read_csv(biology / "spatial_hallmark_ranks.csv")
    terms = pd.read_csv(biology / "spatial_hallmark.csv", float_precision="round_trip")
    require(set(ranks.dataset) == set(SECTIONS) == set(terms.dataset), "Spatial cohorts")
    for dataset, table in ranks.groupby("dataset"):
        ordered = table.sort_values(["rho", "gene"], ascending=[False, True])
        require(ordered.gene.nunique() == len(ordered) == N_GENES, dataset)
        for direction, query in [("top", ordered.head(N_QUERY)), ("low", ordered.tail(N_QUERY))]:
            rows = terms.loc[(terms.dataset == dataset) & (terms.direction == direction)]
            require(rows.pathway.nunique() == len(rows) == 49, "Hallmark term count")
            require(rows.bg_n.eq(N_GENES).all() and rows.query_n.eq(N_QUERY).all(), "Gene counts")
            genes = set(query.gene)
            for row in rows.itertuples():
                hits = set(row.genes.split(";")) if pd.notna(row.genes) else set()
                require(len(hits) == row.overlap_n and hits <= genes, row.pathway)
            p = hypergeom.sf(rows.overlap_n - 1, N_GENES, rows.term_in_bg_n, N_QUERY)
            q = bh_fdr(p)
            np.testing.assert_allclose(rows.pvalue, p, rtol=1e-10, atol=0)
            np.testing.assert_allclose(rows.fdr, q, rtol=1e-10, atol=0)
            np.testing.assert_array_equal(rows.leading, (q == q.min()) & (q < 0.05))
    print(f"Verified {len(terms)} spatial Hallmark tests (Table S8).")


def check_tissue():
    directory = REF / "spatial"
    scores = pd.read_csv(directory / "spot_scores.csv.gz", float_precision="round_trip")
    require(not scores.duplicated(["dataset", "section", "barcode"]).any(), "Duplicate spot")
    sections = pd.read_csv(directory / "tissue_metrics_by_section.csv")
    expected = {(ds, sec, method) for ds, names in SECTIONS.items() for sec in names for method in METHODS}
    keys = sections.set_index(["dataset", "section", "method"], verify_integrity=True).index
    require(set(keys) == expected, "Expected five scores for each of 16 sections")
    groups = scores.loc[scores.eligible].groupby(["dataset", "section"])
    for row in sections.itertuples():
        frame = groups.get_group((row.dataset, row.section))
        require(len(frame) == row.evaluated and frame.truth.sum() == row.positive, row.section)
        observed = roc_auc_score(frame.truth, frame[row.method])
        np.testing.assert_allclose(observed, row.AUROC, atol=1e-10, rtol=0)
    for dataset, key in [("E-MTAB-11720", "emtab11720"), ("GSE208253", "gse208253")]:
        wide = sections.loc[sections.dataset.eq(dataset)].pivot(index="section", columns="method", values="AUROC")
        wide = wide.loc[list(SECTIONS[dataset]), METHODS]
        count, mean = "mice", "mouse_mean"
        if dataset == "GSE208253":
            wide = wide.groupby(PATIENTS, sort=False).mean()
            count, mean = "patients", "patient_mean"
            patients = pd.read_csv(directory / "gse208253_auroc_by_patient.csv", index_col="patient")
            pd.testing.assert_frame_equal(wide.rename_axis(columns=None), patients, atol=1e-10, rtol=0)
        summary = pd.read_csv(directory / f"{key}_auroc_summary.csv", index_col="method").loc[METHODS]
        require(summary[count].eq(len(wide)).all(), f"Incorrect subject count for {dataset}")
        intervals = [bootstrap_mean_ci(wide[method].to_numpy()) for method in METHODS]
        np.testing.assert_allclose(wide.mean(), summary[mean], atol=1e-10, rtol=0)
        np.testing.assert_allclose(intervals, summary[["low95", "high95"]], atol=1e-10, rtol=0)
    for name, observed in regional_tables(scores).items():
        expected_table = pd.read_csv(REF / "biology" / name)
        pd.testing.assert_frame_equal(observed, expected_table, atol=1e-10, rtol=0, check_names=False)
    print("Confirmed 80 section AUROCs, subject means and intervals, and patient-level comparisons for Fig. 3C and D.")


def plot_reference(with_images):
    import step10_plot_fig2 as fig2

    target = PROJECT / "figures/reference"
    fig2.FIG_DIR = target
    fig2.plot_figure2()

    import step18_plot_fig3 as fig3
    fig3.FIG_DIR = target
    fig3.BIO = REF / "biology"
    fig3.main()
    if with_images:
        import step19_plot_fig4_fig5 as maps
        import plot_supplementary as supplement
        maps.FIG_DIR = supplement.FIG_DIR = target
        maps.SPATIAL = supplement.SPATIAL = REF / "spatial"
        maps.main()
        supplement.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Also draw Figs. 2 and 3.")
    parser.add_argument("--with-images", action="store_true", help="Draw all figures using local H&E images.")
    args = parser.parse_args()
    check_cells()
    check_tissue()
    check_hallmark()
    if args.plot or args.with_images:
        plot_reference(args.with_images)
