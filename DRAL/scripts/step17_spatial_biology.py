"""Summarize tumor programs and patient-level regional differences."""
import config as cfg
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, wilcoxon
from step16_evaluate_spatial import PATIENTS, bootstrap_mean_ci

BIO = cfg.OUT / "biology"
PROGRAMS = cfg.SPATIAL_INFO / "evaluation/E_MTAB_11720"
SIGNATURES = ["undifferentiated", "neuronal", "cell_cycle"]
QUINTILES = ["Q1", "Q2", "Q3", "Q4", "Q5"]
SQUAMOUS_LABEL = "SCC and squamous epithelium"
OTHER = "Non-epithelial"
SQUAMOUS = {"SCC", "Non-cancerous Mucosa", "Keratin"}


def xenograft(frame):
    human = frame.loc[frame.eligible & frame.truth.eq(1)]
    cfg.require(len(human) == 7424 and human.tissue_annotation.eq("human").all(), "Human spot count")
    rows = []
    curves = []
    cfg.require(set(human.section) == set(cfg.SECTIONS["E-MTAB-11720"]), "Xenograft mice")
    for sec, group in human.groupby("section"):
        programs = pd.read_csv(PROGRAMS / f"{sec}_programs.csv")
        labels = pd.read_csv(cfg.SPATIAL_INFO / f"evaluation/E_MTAB_11720/{sec}.csv")
        data = group.merge(programs, on="barcode", how="left", validate="one_to_one")
        data = data.merge(labels, on="barcode", how="left", validate="one_to_one")
        cfg.require(data.species.eq("human").all() and data.treatment.nunique() == 1, sec)
        cfg.require(np.isfinite(data[["Palbociclib", *SIGNATURES]]).all().all(), sec)
        bins = pd.qcut(data.Palbociclib, 5, labels=QUINTILES)
        curve = data.groupby(bins, observed=True)[SIGNATURES].mean().loc[QUINTILES]
        cfg.require(np.isfinite(curve).all().all(), f"Missing quintile for {sec}")
        curves.append(curve)
        row = dict(section=sec, arm=data.treatment.iloc[0], n_human_spots=len(data),
                   dral_mean=data.Palbociclib.mean())
        for key in SIGNATURES:
            row["rho_" + key] = spearmanr(data.Palbociclib, data[key]).statistic
        rows.append(row)
    table = pd.DataFrame(rows)
    cfg.require(len(table) == 4 and table.notna().all().all(), "Program correlations")

    # Weight mice equally. Each correlation uses all human tumor spots from one mouse.
    trends = pd.concat(curves).groupby(level=0, observed=True).mean().loc[QUINTILES].T.rename_axis("program")
    trends["median_rho"] = [table["rho_" + key].median() for key in SIGNATURES]
    trends["n_spots"] = len(human)
    trends["n_mice"] = len(table)
    cfg.require(np.isfinite(trends).all().all(), "Program trends")
    return table, trends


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
    mice, trends = xenograft(scores.loc[scores.dataset.eq("E-MTAB-11720")])
    core, detail, summary, tests = oral(scores.loc[scores.dataset.eq("GSE208253")])
    return {
        "emtab11720_intra_tumor_summary.csv": mice,
        "emtab11720_program_trends.csv": trends.reset_index(),
        "gse208253_scc_core_vs_edge.csv": core.reset_index(),
        "gse208253_pathology_by_patient.csv": detail.reset_index(),
        "gse208253_pathology_breakdown.csv": summary.reset_index(),
        "gse208253_paired_tests.csv": tests,
    }


def main():
    BIO.mkdir(exist_ok=True, parents=True)
    scores = pd.read_csv(cfg.SPATIAL / "spot_scores.csv.gz")
    for name, table in regional_tables(scores).items():
        table.to_csv(BIO / name, index=False)
        print(name, table.round(6).to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
