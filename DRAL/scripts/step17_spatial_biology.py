"""Test UMI-adjusted tumor Hallmark enrichment and paired tissue differences."""
import sys
import config as cfg
import pandas as pd
import numpy as np
from scipy import sparse
from scipy.stats import rankdata, wilcoxon
from step11_hallmark_enrichment import N_QUERY, REFERENCE, load_hallmark_gmt_fixed, run_ora
from step16_evaluate_spatial import PATIENTS, bootstrap_mean_ci

sys.path.insert(0, str(cfg.PROJECT / "src/dral"))
from panel_normalization import normalize_panel_umi

BIO = cfg.OUT / "biology"
SQUAMOUS_LABEL = "SCC and squamous epithelium"
OTHER = "Non-epithelial"
SQUAMOUS = {"SCC", "Non-cancerous Mucosa", "Keratin"}


def partial_correlations(expression, scores, umi):
    """Partial Spearman correlations within one section using average ranks for ties."""
    x = rankdata(expression, axis=0)
    y = rankdata(scores)
    z = rankdata(umi)
    x -= x.mean(axis=0)
    y -= y.mean()
    z -= z.mean()
    cfg.require(np.isfinite(z @ z) and z @ z > 0, "Human UMI ranks must vary")
    direction = z / np.linalg.norm(z)
    x -= np.outer(direction, direction @ x)
    y -= direction * (direction @ y)
    norm = np.linalg.norm(x, axis=0) * np.linalg.norm(y)
    cfg.require(np.isfinite(norm).all() and norm.max() > 0, "Invalid partial ranks")
    return np.divide(y @ x, norm, out=np.zeros(x.shape[1]), where=norm > 0)


def tumor_rankings(scores):
    folder = cfg.SPATIAL / "inputs"
    genes = np.load(folder / "Palbociclib_genes.npy").astype(str)
    cfg.require(len(set(genes)) == cfg.N_GENES == len(genes), "Palbociclib gene panel")
    cohorts = []
    for dataset, sections in cfg.SECTIONS.items():
        tumor_label = "human" if dataset == "E-MTAB-11720" else "SCC"
        patients = []
        total = 0
        for section in sections:
            path = folder / dataset / section
            spots = pd.read_csv(path / "spots.csv").set_index("barcode", verify_integrity=True)
            cfg.require("human_umi" in spots, "Run Step 14 to record total human UMI counts.")
            rows = scores.loc[scores.dataset.eq(dataset) & scores.section.eq(section)]
            cfg.require(len(rows) == len(spots), section)
            data = rows.set_index("barcode", verify_integrity=True).loc[spots.index]
            tumor = data.eligible & data.truth.eq(1)
            cfg.require(tumor.equals(data.tissue_annotation.eq(tumor_label)), section)
            total += int(tumor.sum())
            counts = sparse.load_npz(path / "Palbociclib.npz")[tumor.to_numpy()]
            x = normalize_panel_umi(counts.toarray())
            rho = partial_correlations(x, data.loc[tumor, "Palbociclib"], spots.loc[tumor, "human_umi"])
            subject = section if dataset == "E-MTAB-11720" else PATIENTS[section]
            patients.append(pd.Series(rho, index=genes, name=subject))
        by_subject = pd.concat(patients, axis=1).T.groupby(level=0).mean()
        expected = (7424, 4) if dataset == "E-MTAB-11720" else (15395, 10)
        cfg.require((total, len(by_subject)) == expected, dataset)
        mean = by_subject.mean(axis=0)
        cohorts.append(pd.DataFrame(dict(dataset=dataset, gene=genes, rho=mean.loc[genes].to_numpy())))
    return pd.concat(cohorts, ignore_index=True)


def spatial_enrichment(rankings, sets):
    results = []
    for dataset, group in rankings.groupby("dataset"):
        genes = group.sort_values(["rho", "gene"], ascending=[False, True]).gene
        background = set(genes)
        cfg.require(len(background) == cfg.N_GENES == len(genes), dataset)
        for direction, query in [("top", genes.head(N_QUERY)), ("low", genes.tail(N_QUERY))]:
            table = run_ora(set(query), background, sets, f"{dataset}_umi_{direction}")
            table["dataset"] = dataset
            table["direction"] = direction
            table["leading"] = table.fdr.lt(0.05) & table.fdr.eq(table.fdr.min())
            results.append(table)
    return pd.concat(results, ignore_index=True)


def region_means(data, field):
    means = data.groupby(["patient", "section", field]).Palbociclib.mean()
    # An absent region contributes no observation, never a zero.
    return means.groupby(level=["patient", field]).mean().unstack().loc[PATIENTS.unique()]


def paired_summary(panel, table, first, second):
    cfg.require(len(table) == 10 and table[[first, second]].notna().all().all(), panel)
    delta = (table[first] - table[second]).to_numpy()
    method = "exact" if (delta != 0).all() and len(np.unique(abs(delta))) == len(delta) else "auto"
    test = wilcoxon(delta, alternative="two-sided", method=method)
    low, high = bootstrap_mean_ci(delta)
    return dict(panel=panel, first=first, second=second, patients=len(delta),
                mean_first=table[first].mean(), mean_second=table[second].mean(),
                mean_delta=delta.mean(), median_delta=np.median(delta),
                low95=low, high95=high, positive=int((delta > 0).sum()),
                paired_wilcoxon_p=test.pvalue)


def pathology(data):
    shown = data.loc[~data.tissue_annotation.isin(["Fold", "Edge Effects"])].copy()
    cfg.require(SQUAMOUS.issubset(set(shown.tissue_annotation)), "Squamous pathology labels")
    is_sq = shown.tissue_annotation.isin(SQUAMOUS)
    shown["compartment"] = np.where(is_sq, SQUAMOUS_LABEL, OTHER)
    shown["category"] = shown.tissue_annotation.mask(is_sq, SQUAMOUS_LABEL)
    broad = region_means(shown, "compartment")
    detail = region_means(shown, "category")
    detail[OTHER] = broad[OTHER]
    np.testing.assert_allclose(detail[SQUAMOUS_LABEL], broad[SQUAMOUS_LABEL])
    summary = pd.DataFrame({"patients": detail.count(), "patient_mean": detail.mean()})
    summary["spots"] = shown.groupby("category").size()
    summary.loc[OTHER, "spots"] = (~is_sq).sum()
    summary["spots"] = summary.spots.astype(int)
    return detail, summary.sort_values("patient_mean", ascending=False)


def oral(frame):
    valid = frame.loc[frame.eligible]
    cfg.require(len(valid) == 24182 and valid.truth.sum() == 15395, "Oral spot count")
    cfg.require(np.isfinite(valid.Palbociclib).all(), "Missing OSCC scores")
    cfg.require(valid.section.map(PATIENTS).eq(valid.patient).all(), "Patient mapping")
    regions = []
    for sec in cfg.SECTIONS["GSE208253"]:
        labels = pd.read_csv(cfg.SPATIAL_INFO / f"evaluation/GSE208253/{sec}.csv", keep_default_na=False)
        scc = valid.loc[valid.section.eq(sec) & valid.truth.eq(1)]
        merged = scc.merge(labels, on="barcode", how="left", validate="one_to_one")
        cfg.require(merged.pathology.str.strip().eq("SCC").all(), sec)
        merged["region"] = merged.author_region.str.strip()
        paired = merged.loc[merged.region.isin(["core", "edge"])]
        counts = paired.region.value_counts()
        cfg.require(min(counts.get("core", 0), counts.get("edge", 0)) >= 5, sec)
        regions.append(paired)
    paired = pd.concat(regions, ignore_index=True)
    cfg.require(len(paired) == 8931, "SCC core and edge count")
    core = region_means(paired, "region")
    core["core_minus_edge"] = core.core - core.edge
    detail, summary = pathology(valid)
    tests = pd.DataFrame([paired_summary("Fig3C", core, "core", "edge"),
                          paired_summary("Fig3D", detail, SQUAMOUS_LABEL, OTHER)])
    return core, detail, summary, tests


def regional_tables(scores):
    cfg.require(not scores.duplicated(["dataset", "section", "barcode"]).any(), "Spot keys")
    core, detail, summary, tests = oral(scores.loc[scores.dataset.eq("GSE208253")])
    return {
        "gse208253_scc_core_vs_edge.csv": core.reset_index(),
        "gse208253_pathology_by_patient.csv": detail.reset_index(),
        "gse208253_pathology_breakdown.csv": summary.reset_index(),
        "gse208253_paired_tests.csv": tests,
    }


def main():
    BIO.mkdir(exist_ok=True, parents=True)
    scores = pd.read_csv(cfg.SPATIAL / "spot_scores.csv.gz")
    sets = load_hallmark_gmt_fixed(REFERENCE / "MSigDB_Hallmark_2020.gmt")
    rankings = tumor_rankings(scores)
    ora = spatial_enrichment(rankings, sets)
    rankings.to_csv(BIO / "spatial_hallmark_ranks.csv", index=False)
    ora.to_csv(BIO / "spatial_hallmark.csv", index=False)
    print(ora.loc[ora.fdr < 0.05, ["dataset", "direction", "pathway", "overlap_n", "fdr"]])
    for name, table in regional_tables(scores).items():
        table.to_csv(BIO / name, index=False)
        print(name, table.round(6).to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
