"""Evaluate tissue localization and bootstrap mice or patients."""
from config import (SPLIT_SEED, SECTIONS, SEEDS, SPATIAL, SPATIAL_INFO, SPATIAL_SOURCES,
                    load_patients, read, require)
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

KEYS = ["dataset", "section", "barcode"]
PATIENTS = load_patients()
METHODS = [*SPATIAL_SOURCES, "tumor_markers", "proliferation"]
STAGES = ("raw_ensemble", "local_score")


def frozen_scores():
    from step15_train_spatial_dral import (FOLDS, INPUT, adaptation_sections, complete,
                                           fingerprint, held_sections)

    frames = []
    for dataset, sections in SECTIONS.items():
        signatures = {drug: fingerprint(dataset, drug) for drug in SPATIAL_SOURCES}
        for sec in sections:
            folder = FOLDS / dataset / sec
            frame = pd.read_csv(INPUT / dataset / sec / "spots.csv").set_index("barcode", verify_integrity=True)
            for method, signature in signatures.items():
                path = folder / f"{method}.csv"
                require(complete(path, signature), f"Incomplete or stale predictions at {path}. Rerun Step 15.")
                receipt = read(path.with_suffix(".json"))
                require(receipt["adaptation_sections"] == adaptation_sections(dataset, sec)
                        and receipt["held_sections"] == held_sections(dataset, sec)
                        and not receipt["target_labels_read"] and receipt["section"] == sec
                        and receipt["dataset"] == dataset and receipt["method"] == method
                        and [entry["seed"] for entry in receipt["seeds"]] == SEEDS, str(path))
                pred = pd.read_csv(path).set_index("barcode", verify_integrity=True)
                require(len(pred) == len(frame) == receipt["rows"], str(path))
                pred = pred.loc[frame.index]
                require(np.array_equal(pred[["pixel_x", "pixel_y"]], frame[["pixel_x", "pixel_y"]])
                        and pred.spatial_score.between(0, 1).all(), str(path))
                frame[method] = pred.spatial_score
                for stage in STAGES:
                    require(pred[stage].between(0, 1).all(), str(path))
                    frame[f"{method}_{stage}"] = pred[stage]
            if dataset == "GSE208253":
                frame["patient"] = PATIENTS[sec]
            frames.append(frame.reset_index().assign(dataset=dataset, section=sec))
    return pd.concat(frames, ignore_index=True)


def attach_annotations(frame):
    labels = []
    expected = {(ds, sec) for ds, sections in SECTIONS.items() for sec in sections}
    if set(frame[KEYS[:2]].itertuples(index=False, name=None)) != expected:
        raise ValueError("The evaluation requires all sixteen sections.")
    for dataset, section in sorted(expected):
        lab = pd.read_csv(SPATIAL_INFO / f"evaluation/{dataset.replace('-', '_')}/{section}.csv", keep_default_na=False)
        if dataset == "GSE208253":
            state = lab.pathology.str.strip()
            keep = ~state.str.casefold().isin(["", "artifact", "cautery"])
            positive = state.eq("SCC")
        else:
            state = lab.species.str.strip()
            keep = state.isin(["human", "mouse"])
            positive = state.eq("human")
        labels.append(pd.DataFrame({"dataset": dataset, "section": section, "barcode": lab.barcode,
                                    "tissue_annotation": state, "eligible": keep, "truth": positive.astype(int)}))
    result = frame.merge(pd.concat(labels), on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not result._merge.eq("both").all():
        raise ValueError("A scored spot has no matching annotation record.")
    return result.drop(columns="_merge")


def evaluate(frame):
    rows = []
    for (ds, sec), group in frame.groupby(KEYS[:2], sort=False):
        valid = group.loc[group.eligible]
        truth = valid.truth.to_numpy()
        require(len(np.unique(truth)) == 2, sec)
        for method in METHODS:
            scores = valid[method].to_numpy()
            # The marker scores have no ensembling or smoothing stages.
            stages = {}
            if method in SPATIAL_SOURCES:
                for stage in STAGES:
                    stages[f"{stage}_AUROC"] = roc_auc_score(truth, valid[f"{method}_{stage}"])
            rows.append(dict(dataset=ds, section=sec, method=method, in_tissue=len(group),
                             evaluated=len(valid), positive=int(truth.sum()),
                             **stages,
                             AUROC=roc_auc_score(truth, scores),
                             AUPRC=average_precision_score(truth, scores),
                             positive_mean=scores[truth == 1].mean(),
                             negative_mean=scores[truth == 0].mean(),
                             mean_difference=scores[truth == 1].mean() - scores[truth == 0].mean()))
    by = pd.DataFrame(rows)
    macro = by.groupby(["dataset", "method"], sort=False).agg(
        sections=("section", "size"), in_tissue=("in_tissue", "sum"), evaluated=("evaluated", "sum"),
        positive=("positive", "sum"), raw_ensemble_AUROC=("raw_ensemble_AUROC", "mean"),
        local_score_AUROC=("local_score_AUROC", "mean"), AUROC=("AUROC", "mean"), AUPRC=("AUPRC", "mean"),
        positive_mean=("positive_mean", "mean"), negative_mean=("negative_mean", "mean"),
        mean_difference=("mean_difference", "mean")).reset_index()
    return by, macro


def bootstrap_mean_ci(values):
    """Resample subjects 50,000 times and return the central 95% interval for the mean."""
    rng = np.random.default_rng(SPLIT_SEED)
    draws = rng.choice(values, size=(50000, len(values))).mean(axis=1)
    return np.quantile(draws, [.025, .975])


def summarize_auroc(by):
    # Each xenograft section represents one mouse. Average repeated sections within each patient.
    for dataset in SECTIONS:
        sections = by.loc[by.dataset.eq(dataset)].pivot(index="section", columns="method", values="AUROC")
        sections = sections.loc[list(SECTIONS[dataset]), METHODS]
        require(np.isfinite(sections).all().all(), f"Missing AUROC for {dataset}")
        if dataset == "GSE208253":
            units = sections.groupby(PATIENTS, sort=False).mean()
            units.to_csv(SPATIAL / "gse208253_auroc_by_patient.csv")
            summary = pd.DataFrame({"patients": units.count(), "patient_mean": units.mean()})
            output = "gse208253_auroc_summary.csv"
        else:
            units = sections
            require(len(units) == 4, "Expected four xenograft mice")
            summary = pd.DataFrame({"mice": units.count(), "mouse_mean": units.mean()})
            output = "emtab11720_auroc_summary.csv"
        summary[["low95", "high95"]] = [bootstrap_mean_ci(units[key].to_numpy()) for key in METHODS]
        summary.to_csv(SPATIAL / output)
        print(dataset, summary.round(4).to_string(), sep="\n")


def main():
    frame = attach_annotations(frozen_scores())
    by, macro = evaluate(frame)
    require(len(by) == sum(map(len, SECTIONS.values())) * len(METHODS), "Missing section metrics")
    tumor = by.loc[by.method.isin(SPATIAL_SOURCES)].pivot(
        index=["dataset", "section"], columns="method", values="positive_mean")
    order = [(ds, section) for ds, sections in SECTIONS.items() for section in sections]
    tumor = tumor.loc[order, list(SPATIAL_SOURCES)]
    require(np.isfinite(tumor).all().all(), "Missing tumor score")
    tumor.to_csv(SPATIAL / "tumor_scores_by_section.csv")
    tumor.groupby(level="dataset").mean().to_csv(SPATIAL / "tumor_scores_macro.csv")
    frame.to_csv(SPATIAL / "spot_scores.csv.gz", index=False)
    by.to_csv(SPATIAL / "tissue_metrics_by_section.csv", index=False)
    macro.to_csv(SPATIAL / "tissue_metrics_section_macro.csv", index=False)
    print(macro.round(4).to_string(index=False))
    summarize_auroc(by)


if __name__ == "__main__":
    main()
