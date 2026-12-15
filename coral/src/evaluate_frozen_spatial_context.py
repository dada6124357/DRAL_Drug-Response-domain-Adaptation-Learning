"""Compare previously frozen spatial scores to author tissue annotations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/spatial_response_context_final"
METRICS = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "auroc", "auprc_ap"]
KEYS = ["dataset", "section", "barcode"]


def read_predictions(folder):
    path = folder / "predictions.csv.gz"
    receipt = json.loads((folder / "prediction_receipt.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("Prediction file changed after freezing.")
    frame = pd.read_csv(path)
    if len(frame) != receipt["rows"] or frame.duplicated(KEYS).any() or receipt["threshold"] != 0.5:
        raise ValueError("The rows or decision threshold disagree with the receipt.")
    if receipt["score_columns"] != ["spatial_context"]:
        raise ValueError("Expected the final spatial CORAL score.")
    return frame, receipt["score_columns"]


def attach_annotations(frame):
    labels = []
    expected = {("GSE208253", f"sample_{i}") for i in range(1, 13)} | {("E-MTAB-11720", s) for s in ("A1", "B1", "C1", "D1")}
    if set(frame[KEYS[:2]].itertuples(index=False, name=None)) != expected:
        raise ValueError("The evaluation requires all sixteen sections.")
    for dataset, section in sorted(expected):
        lab = pd.read_csv(ROOT.parent / f"paper_results/spatial_stage/evaluation/{dataset.replace('-', '_')}/{section}.csv", keep_default_na=False)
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


def metrics(truth, scores):
    predicted = scores >= 0.5
    tn, fp, fn, tp = np.bincount(2 * np.asarray(truth, dtype=int) + predicted.astype(int), minlength=4)
    if min(tp + fn, tn + fp) == 0:
        raise ValueError("Both tissue classes are required.")
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "accuracy": (tp + tn) / len(truth),
            "balanced_accuracy": (sensitivity + specificity) / 2, "sensitivity": sensitivity, "specificity": specificity,
            "f1": 2 * tp / (2 * tp + fp + fn), "auroc": roc_auc_score(truth, scores),
            "auprc_ap": average_precision_score(truth, scores)}


def evaluate(frame, methods):
    per_section, aggregate = [], []
    for dataset, cohort in frame.groupby("dataset", sort=False):
        for section, part in [*cohort.groupby("section", sort=False), ("pooled", cohort)]:
            valid = part.loc[part.eligible]
            for method in methods:
                row = {"dataset": dataset, "section": section, "method": method, "in_tissue": len(part),
                       "evaluated": len(valid), "excluded": len(part) - len(valid), "positive": int(valid.truth.sum()),
                       **metrics(valid.truth.to_numpy(), valid[method].to_numpy())}
                (aggregate if section == "pooled" else per_section).append(row)
    by = pd.DataFrame(per_section)
    macro = by.groupby(["dataset", "method"], sort=False).agg({
        **dict.fromkeys(METRICS, "mean"),
        **dict.fromkeys(["in_tissue", "evaluated", "excluded", "positive", "tn", "fp", "fn", "tp"], "sum"),
    }).reset_index().assign(section="section_macro")
    return by, pd.concat([macro, pd.DataFrame(aggregate)], ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    frame, methods = read_predictions(args.out)
    annotated = attach_annotations(frame)
    by, summary = evaluate(annotated, methods)
    by.to_csv(args.out / "metrics_by_section.csv", index=False)
    summary.to_csv(args.out / "metrics_summary.csv", index=False)
    print(summary.loc[summary.section.eq("section_macro"), ["dataset", "method", *METRICS]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
