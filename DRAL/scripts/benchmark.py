"""Data access and score standardization for comparator models."""
import argparse
from config import (INPUTS, N_GENES, OUT, PROJECT, SEEDS, TASKS, bulk_path,
                    read, require)
import numpy as np

PROTOS = PROJECT / "src/model_prototypes"
SCORES = OUT / "benchmark"


def tasks():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, nargs="+", default=TASKS)
    return parser.parse_args().task


def inputs(task):
    acc = task.split("_")[0]
    split = read(INPUTS / task / "split.json")
    with np.load(bulk_path(acc)) as source, np.load(INPUTS / task / "expression.npz") as target:
        require(np.array_equal(source["genes"], target["genes"]), task + " gene order")
        require(len(source["genes"]) == N_GENES, task)
        for src, key in [("train", "source_train"), ("val", "source_validation"), ("test", "source_test")]:
            require(np.array_equal(source[src], split[key]), task + " source split")
        adapt = np.asarray(split["target_adaptation"])
        test = np.asarray(split["target_evaluation"])
        require(not np.intersect1d(adapt, test).size, task + " target split")
        return dict(sx=source["expression_as_archived"], sy=source["response_class"],
                    sid=source["sample_ids"], genes=source["genes"],
                    tr=source["train"], va=source["val"], ad=adapt, ev=test,
                    x=target["expression_as_archived"], ids=target["cell_ids"])


def standardize(scores, adapt_scores):
    """Standardize evaluation scores with the adaptation mean and sample SD for this fit."""
    require(adapt_scores.ndim == 1 and len(adapt_scores) > 1 and np.isfinite(adapt_scores).all(),
            "Invalid adaptation scores")
    mean = float(adapt_scores.mean())
    sd = float(adapt_scores.std(ddof=1))
    return (scores - mean) / max(sd, 1e-6), mean, sd


def save_scores(task, method, seed, ids, values, adapt_scores):
    require(values.shape == ids.shape and np.isfinite(values).all(), f"{task} {method} {seed}")
    zscore, mean, sd = standardize(values, adapt_scores)
    path = SCORES / method / task / f"seed_{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=ids, score=values, zscore=zscore, reference_mean=mean,
                        reference_sd=sd, seed=seed, method=method, target_labels_read=False)
