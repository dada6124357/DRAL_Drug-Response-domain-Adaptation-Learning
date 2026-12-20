"""Compare four ensembles and bootstrap cells within task and label strata."""
from collections import defaultdict

from benchmark import SCORES
from config import (ANNOTATIONS, CELL_SEED, DRUGS, INPUTS, LINES, OUT, PREDICTIONS,
                    SEEDS, TASKS, read, require)
from step05_evaluate_dral import metrics
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

METHODS = ("DRAL", "SpaRx", "SCAD", "scDEAL")
THRESHOLD = 0.0
METRICS = ("AUROC", "AP", "F1")
REPLICATES = 5000


def weighted_f1(labels, predicted, weights):
    """Compute F1 using the multiplicity of each cell in each bootstrap sample."""
    true_positive = weights @ ((labels == 1) & predicted)
    denominator = weights @ (labels + predicted)
    return np.divide(2 * true_positive, denominator, out=np.zeros(len(weights)), where=denominator > 0)


def weighted_curves(labels, scores, weights):
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    weights = weights[:, order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(scores)) + 1]
    positive = np.add.reduceat(weights * labels, boundaries, axis=1)
    negative = np.add.reduceat(weights * (1 - labels), boundaries, axis=1)
    tp = np.cumsum(positive, axis=1)
    fp = np.cumsum(negative, axis=1)
    n_pos, n_neg = positive.sum(axis=1), negative.sum(axis=1)
    auc = (positive * (n_neg[:, None] - fp + 0.5 * negative)).sum(axis=1) / (n_pos * n_neg)
    ap = ((positive / n_pos[:, None]) * tp / np.maximum(tp + fp, 1)).sum(axis=1)
    return auc, ap


def resample_weights(labels, library, seed):
    strata = list(labels.groupby([library, "truth"], sort=True).indices.values())
    rng = np.random.default_rng(seed)
    return np.array([
        np.bincount(np.concatenate([
            rng.choice(group, size=len(group), replace=True) for group in strata
        ]), minlength=len(labels))
        for _ in range(REPLICATES)
    ])


def bootstrap_weights(task, cells):
    if task in ("GSE131984", "GSE163836"):
        library, seed = ("library", 20261103) if task == "GSE131984" else ("gsm", 20261029)
        meta = pd.read_csv(ANNOTATIONS / f"{task}.csv").set_index("cell_id").loc[cells.cell_id]
        require(np.array_equal(meta.truth, cells.truth) and meta[library].notna().all(), task)
        return resample_weights(meta, library, seed)
    # Each class has one group per cell line. Resample within each line and class.
    index = TASKS.index(task) - TASKS.index("GSE298567_" + LINES[0])
    return resample_weights(cells.assign(line=task), "line", CELL_SEED + index)


def interval(draws):
    bounds = {}
    for name, values in zip(METRICS, draws, strict=True):
        bounds[name + "_low"], bounds[name + "_high"] = np.quantile(values, [0.025, 0.975])
    return bounds


def scores_for(task, method, seed, ids):
    folder = PREDICTIONS if method == "DRAL" else SCORES / method
    path = folder / task / f"seed_{seed}.npz"
    with np.load(path) as pred:
        require(pred["seed"].item() == seed and not pred["target_labels_read"].item(), str(path))
        if method != "DRAL":
            require(pred["method"].item() == method, str(path))
        require(np.array_equal(pred["ids"], ids), f"Cell order mismatch: {path}")
        require({"zscore", "reference_mean", "reference_sd"}.issubset(pred.files),
                f"Rerun the {method} prediction step. Missing standardized scores in {path}.")
        scores = pred["zscore"].astype(float)
        require(scores.shape == ids.shape and np.isfinite(scores).all(), str(path))
        return scores


def main():
    rows, seeds, predictions = [], [], []
    draws = defaultdict(list)
    reference = pd.read_csv(OUT / "task_metrics.csv").set_index("task")
    for task in TASKS:
        acc = task.split("_")[0]
        cells = pd.read_csv(INPUTS / task / "labels.csv")
        y = cells.truth.to_numpy()
        require(cells.cell_id.is_unique and set(y) == {0, 1}, task)
        split = read(INPUTS / task / "split.json")
        with np.load(INPUTS / task / "expression.npz") as expr:
            ids = expr["cell_ids"][split["target_evaluation"]]
        require(np.array_equal(cells.cell_id, ids), task)
        weights = bootstrap_weights(task, cells)
        for method in METHODS:
            meta = dict(accession=acc, drug=DRUGS[acc], task=task, method=method, threshold=THRESHOLD)
            scores = []
            for seed in SEEDS:
                score = scores_for(task, method, seed, ids)
                seeds.append(dict(**meta, seed=seed, **metrics(y, score),
                                  F1=f1_score(y, score >= THRESHOLD, zero_division=0)))
                scores.append(score)
            ensemble = np.mean(scores, axis=0)
            values = metrics(y, ensemble)
            if method == "DRAL":
                for key in values:
                    require(np.isclose(values[key], reference.loc[task, key], atol=1e-12, rtol=0),
                            f"{task} {key} disagrees with step05_evaluate_dral.py")
            predicted = ensemble >= THRESHOLD
            values["F1"] = f1_score(y, predicted, zero_division=0)
            boot = np.array([*weighted_curves(y, ensemble, weights), weighted_f1(y, predicted, weights)])
            draws[acc, method].append(boot)
            rows.append(dict(**meta, n_eval=len(y), positive=int(y.sum()), **values, **interval(boot)))
            predictions.append(cells.assign(**meta, score=ensemble, predicted=predicted.astype(int)))
        print(task, len(y), flush=True)

    detail = pd.DataFrame(rows)
    summary = []
    for (acc, method), group in detail.groupby(["accession", "method"], sort=False):
        means = group[list(METRICS)].mean().to_dict()
        boot = np.mean(draws[acc, method], axis=0)
        summary.append(dict(accession=acc, drug=DRUGS[acc], method=method, threshold=THRESHOLD, tasks=len(group),
                            n_eval=group.n_eval.sum(), **means, **interval(boot)))
    summary = pd.DataFrame(summary)
    detail.to_csv(SCORES / "task_metrics.csv", index=False)
    runs = pd.DataFrame(seeds)
    runs.to_csv(SCORES / "seed_metrics.csv", index=False)
    aggregate = runs.groupby(["task", "method"], sort=False)[["AUROC", "F1"]].agg(["mean", "std"])
    aggregate.columns = ["AUROC_mean", "AUROC_sd", "F1_mean", "F1_sd"]
    aggregate.to_csv(SCORES / "shared_panel_seed_summary.csv")
    pd.concat(predictions, ignore_index=True).to_csv(SCORES / "cell_predictions.csv", index=False)
    summary.to_csv(SCORES / "summary.csv", index=False)
    print(summary.round(5).to_string(index=False))
    print("Macro across cohorts")
    print(summary.groupby("method")[list(METRICS)].mean().round(5))


if __name__ == "__main__":
    main()
