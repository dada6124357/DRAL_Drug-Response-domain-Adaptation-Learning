"""Fit DRAL on labeled bulk profiles and unlabeled adaptation cells."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys
import time

from benchmark import standardize
from config import (CONSENSUS, INPUTS, N_GENES, PREDICTIONS, PROJECT, SEEDS,
                    TASKS, TRAINING, bulk_path, read, require, write)
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(PROJECT / "src/dral"))
from domain_lhrt import LowRankHurdleRankTransform
from dral_transfer_model import TransferSettings, fit_transfer, prediction_logits
from spatial_consensus import NeighborhoodConsensus


def source_data(source_path: Path, split: dict):
    with np.load(source_path, allow_pickle=False) as source:
        raw = source["expression_as_archived"]
        y = source["response_class"].astype(np.int64)
        ids = source["sample_ids"]
        genes = source["genes"]
    train = np.asarray(split["source_train"], dtype=np.int64)
    validation = np.asarray(split["source_validation"], dtype=np.int64)
    test = np.asarray(split["source_test"], dtype=np.int64)
    is_ccle = np.char.startswith(ids.astype("U"), "CCLE.")
    # Fit LHRT on training rows separately for each source platform.
    require(len(genes) == N_GENES and not is_ccle.all(), "Invalid bulk input")
    transformed = np.empty(raw.shape, dtype=np.float32)
    for domain in np.unique(is_ccle):
        domain_rows = np.flatnonzero(is_ccle == domain)
        domain_train = train[is_ccle[train] == domain]
        transform = LowRankHurdleRankTransform(components=10, shrinkage=0.5).fit(raw[domain_train])
        transformed[domain_rows] = transform.transform(raw[domain_rows])
    return transformed, y, ids, genes, train, validation, test


def save_run(path: Path, ids: np.ndarray, scores: np.ndarray, adapt_scores: np.ndarray,
             method: str, seed: int, source_val_auc: float,
             score_kind: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    zscore, reference_mean, reference_sd = standardize(scores, adapt_scores)
    np.savez_compressed(
        path,
        ids=ids.astype("U96"),
        score=np.asarray(scores, dtype=np.float32),
        zscore=np.asarray(zscore, dtype=np.float32),
        reference_mean=np.float32(reference_mean),
        reference_sd=np.float32(reference_sd),
        method=np.asarray(method),
        seed=np.int64(seed),
        score_kind=np.asarray(score_kind),
        source_validation_auroc=np.float32(source_val_auc),
        target_labels_read=np.asarray(False),
    )


def train_task(task, device):
    folder = INPUTS / task
    split = read(folder / "split.json")
    acc = task.split("_")[0]
    source_x, source_y, source_ids, source_genes, source_train, source_val, source_test = source_data(
        bulk_path(acc), split
    )
    # Fit the transform and neighborhood graph on adaptation cells. Evaluation cells only query them.
    target_path = folder / "expression.npz"
    with np.load(target_path, allow_pickle=False) as target:
        target_raw = target["expression_as_archived"]
        target_ids = target["cell_ids"]
        target_genes = target["genes"]
    if not np.array_equal(source_genes, target_genes):
        raise ValueError(f"Gene panel/order differs in {task}.")
    adaptation_ix = np.asarray(split["target_adaptation"], dtype=np.int64)
    evaluation_ix = np.asarray(split["target_evaluation"], dtype=np.int64)
    if set(adaptation_ix).intersection(evaluation_ix):
        raise ValueError(f"Target adaptation and evaluation indices overlap in {task}.")
    target_transform = LowRankHurdleRankTransform(components=10, shrinkage=0.5).fit(target_raw[adaptation_ix])
    target_adapt = target_transform.transform(target_raw[adaptation_ix])
    target_eval = target_transform.transform(target_raw[evaluation_ix])
    graph = NeighborhoodConsensus(**CONSENSUS).fit(target_adapt)
    print(f"\n{task}: source={len(source_x)}, adapt={len(adaptation_ix)}, evaluation={len(evaluation_ix)}", flush=True)

    for seed in SEEDS:
        start = time.perf_counter()
        model, history = fit_transfer(
            source_x, source_y, source_train, source_val, target_adapt,
            seed, TransferSettings(**TRAINING), device,
        )
        adapt_logits = prediction_logits(model, torch.as_tensor(target_adapt, device=device))
        eval_logits = prediction_logits(model, torch.as_tensor(target_eval, device=device))
        val_logits = prediction_logits(model, torch.as_tensor(source_x[source_val], device=device))
        test_logits = prediction_logits(model, torch.as_tensor(source_x[source_test], device=device))
        adapt_prob = 1.0 / (1.0 + np.exp(-np.clip(adapt_logits, -30, 30)))
        eval_prob = 1.0 / (1.0 + np.exp(-np.clip(eval_logits, -30, 30)))
        diffused = graph.smooth_reference(adapt_prob)
        adapt_scores = graph.query(target_adapt, adapt_prob, diffused)
        eval_scores = graph.query(target_eval, eval_prob, diffused)
        source_val_auc = max(row["source_validation_auroc"] for row in history)
        out = PREDICTIONS / task / f"seed_{seed}.npz"
        save_run(out, target_ids[evaluation_ix], eval_scores, adapt_scores, "coral", seed, source_val_auc,
                 "inductive_neighborhood_probability")
        np.savez_compressed(
            out.with_name(f"seed_{seed}_diagnostics.npz"),
            source_validation_ids=source_ids[source_val],
            source_validation_logits=val_logits.astype(np.float32),
            source_validation_y=source_y[source_val],
            source_test_ids=source_ids[source_test],
            source_test_logits=test_logits.astype(np.float32),
            source_test_y=source_y[source_test],
            evaluation_raw_logits=eval_logits.astype(np.float32),
            adaptation_raw_mean=np.float32(adapt_logits.mean()),
            adaptation_raw_sd=np.float32(adapt_logits.std(ddof=1)),
        )
        pd.DataFrame(history).to_csv(out.with_name(f"seed_{seed}_history.csv"), index=False)
        print(f"  CORAL seed={seed}: source-val AUROC={source_val_auc:.3f}; {time.perf_counter()-start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train DRAL single-cell tasks")
    parser.add_argument("--task", choices=TASKS, nargs="+", default=TASKS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    packages = {name: version(name) for name in
                ("torch", "numpy", "scikit-learn", "scipy", "pandas", "rdata", "openpyxl")}
    print("Device", device, "seeds", SEEDS, flush=True)
    for task in args.task:
        train_task(task, device)
        write(PREDICTIONS / task / "environment.json",
              dict(python=sys.version, packages=packages, genes=N_GENES, seeds=SEEDS,
                   device=str(device), training=TRAINING, consensus=CONSENSUS))


if __name__ == "__main__":
    main()
