"""Step 05. Average cell z-scores and bulk test margins before evaluation."""
from config import (DRUGS, INPUTS, N_GENES, OUT, PREDICTIONS, SEEDS, TASKS,
                    TRAINING, CONSENSUS, read, require)
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def metrics(truth, score):
    return dict(AUROC=roc_auc_score(truth, score), AP=average_precision_score(truth, score))


def evaluate(task, seeds):
    acc = task.split("_")[0]
    keys = dict(accession=acc, drug=DRUGS[acc], task=task, panel=N_GENES)
    folder = PREDICTIONS / task
    env = read(folder / "environment.json")
    require(env["genes"] == N_GENES and env["seeds"] == SEEDS, task + " panel or seeds")
    require(env["training"] == TRAINING and env["consensus"] == CONSENSUS, task + " settings")
    cells = pd.read_csv(INPUTS / task / "labels.csv").assign(**keys)
    raw = []
    cols = []
    bulk_margins = []
    bulk_labels = None
    for seed in SEEDS:
        prefix = f"seed_{seed}"
        history = pd.read_csv(folder / f"{prefix}_history.csv")
        with np.load(folder / f"{prefix}.npz") as pred, np.load(folder / f"{prefix}_diagnostics.npz") as diag:
            require(np.array_equal(pred["ids"], cells.cell_id) and not pred["target_labels_read"].item(), task)
            require(pred["seed"].item() == seed and np.isfinite(history.values).all(), prefix)
            val = metrics(diag["source_validation_y"], diag["source_validation_logits"])["AUROC"]
            require(np.isclose(val, history.source_validation_auroc.max()), "Checkpoint mismatch")
            ids = pd.Index(diag["source_test_ids"])
            require(ids.is_unique and not ids.hasnans, f"{task} {prefix}: invalid bulk test IDs")
            labels = pd.Series(diag["source_test_y"], index=ids)
            margins = pd.Series(diag["source_test_logits"], index=ids, dtype=float)
            if bulk_labels is None:
                bulk_labels = labels
            require(len(ids) == len(bulk_labels) and labels.reindex(bulk_labels.index).equals(bulk_labels),
                    f"{task} {prefix}: bulk test lines or labels differ across seeds")
            bulk_margins.append(margins.loc[bulk_labels.index].to_numpy())
            test = roc_auc_score(labels, margins)
            z = pred["zscore"].astype(float)
            # Keep the classifier scores before expression-neighborhood diffusion.
            raw_z = (diag["evaluation_raw_logits"].astype(float) - float(diag["adaptation_raw_mean"]))
            raw_z /= max(float(diag["adaptation_raw_sd"]), 1e-6)
            require(np.isfinite(z).all() and np.isfinite(raw_z).all(), prefix)
            seeds.append(dict(**keys, seed=seed, **metrics(cells.truth, z),
                              raw_AUROC=metrics(cells.truth, raw_z)["AUROC"],
                              source_val_AUROC=val, source_test_AUROC=test))
            raw.append(raw_z)
            cols.append(f"z_{seed}")
            cells[cols[-1]] = z
    cells["ensemble_z"] = cells[cols].mean(axis=1)
    cells["raw_ensemble_z"] = np.mean(raw, axis=0)
    # Table S3 ranks test lines by the mean classifier margin across all fits.
    bulk_auc = roc_auc_score(bulk_labels, np.mean(bulk_margins, axis=0))
    result = dict(**keys, F1=f1_score(cells.truth, cells.ensemble_z >= 0), n_eval=len(cells), positive=int(cells.truth.sum()),
                  source_test_AUROC=bulk_auc,
                  raw_AUROC=metrics(cells.truth, cells.raw_ensemble_z)["AUROC"],
                  **metrics(cells.truth, cells.ensemble_z))
    return cells, result


def main():
    cells, rows, seeds = [], [], []
    for task in TASKS:
        frame, row = evaluate(task, seeds)
        cells.append(frame)
        rows.append(row)
    predictions = pd.concat(cells, ignore_index=True)
    require(not predictions.duplicated(["task", "cell_id"]).any(), "Duplicate evaluation cell")
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["accession", "drug"], as_index=False).agg(
        n_eval=("n_eval", "sum"), tasks=("task", "size"), AUROC=("AUROC", "mean"), AP=("AP", "mean"), F1=("F1", "mean"))
    predictions.to_csv(OUT / "cell_predictions.csv", index=False)
    pd.DataFrame(seeds).to_csv(OUT / "seed_metrics.csv", index=False)
    detail.set_index("task")["source_test_AUROC"].sort_index().to_csv(OUT / "source_test_mean.csv")
    detail.to_csv(OUT / "task_metrics.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(detail.round(5).to_string(index=False))
    print(summary.round(5).to_string(index=False))
    print("Macro across cohorts", summary[["AUROC", "AP", "F1"]].mean().round(5).to_dict())


if __name__ == "__main__":
    main()
