"""Train DRAL with CORAL on unlabeled single-cell or spatial expression."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from domain_lhrt import LowRankHurdleRankTransform
from dral_transfer_model import TransferSettings, fit_transfer, prediction_logits
from spatial_consensus import NeighborhoodConsensus
from panel_normalization import normalize_panel_umi


HERE = Path(__file__).resolve().parents[1]
SEEDS = [11, 22, 33, 44, 55]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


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
    if not is_ccle.any() or is_ccle.all():
        raise ValueError("Source IDs must identify both GDSC and CCLE rows.")
    transformed = np.empty(raw.shape, dtype=np.float32)
    for domain in (False, True):
        domain_rows = np.flatnonzero(is_ccle == domain)
        domain_train = train[is_ccle[train] == domain]
        transform = LowRankHurdleRankTransform(components=10, shrinkage=0.5).fit(raw[domain_train])
        transformed[domain_rows] = transform.transform(raw[domain_rows])
    return transformed, y, ids, genes, train, validation, test


def save_run(path: Path, ids: np.ndarray, scores: np.ndarray, reference_mean: float,
             reference_sd: float, method: str, seed: int, source_val_auc: float,
             score_kind: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    zscore = (scores - reference_mean) / max(reference_sd, 1e-6)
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


def run_single_cell(config: dict, device: torch.device, 
                    seeds: list[int], output_root: Path, training_config: dict,
                    consensus_config: dict) -> None:
    for accession, task in config["single_cell"].items():
        split = read_json(HERE / task["split"])
        source_x, source_y, source_ids, source_genes, source_train, source_val, source_test = source_data(
            HERE / task["source"], split,
        )
        target_path = HERE / task["target"]
        with np.load(target_path, allow_pickle=False) as target:
            target_raw = target["expression_as_archived"]
            target_ids = target["cell_ids"]
            target_genes = target["genes"]
        if not np.array_equal(source_genes, target_genes):
            raise ValueError(f"Gene panel/order differs in {accession}.")
        adaptation_ix = np.asarray(split["target_adaptation"], dtype=np.int64)
        evaluation_ix = np.asarray(split["target_evaluation"], dtype=np.int64)
        if set(adaptation_ix).intersection(evaluation_ix):
            raise ValueError(f"Target adaptation and evaluation indices overlap in {accession}.")
        target_transform = LowRankHurdleRankTransform(components=10, shrinkage=0.5).fit(target_raw[adaptation_ix])
        target_adapt = target_transform.transform(target_raw[adaptation_ix])
        target_eval = target_transform.transform(target_raw[evaluation_ix])
        graph = NeighborhoodConsensus(**consensus_config).fit(target_adapt)
        print(f"\n{accession}: source={len(source_x)}, adapt={len(adaptation_ix)}, evaluation={len(evaluation_ix)}", flush=True)

        for seed in seeds:
            start = time.perf_counter()
            model, history = fit_transfer(
                source_x, source_y, source_train, source_val, target_adapt,
                seed, TransferSettings(**training_config), device,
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
            out = output_root / "single_cell" / accession / "coral" / f"seed_{seed}.npz"
            save_run(out, target_ids[evaluation_ix], eval_scores, float(adapt_scores.mean()),
                     float(adapt_scores.std(ddof=1)), "coral", seed, source_val_auc,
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


def run_spatial(config: dict, device: torch.device, 
                seeds: list[int], output_root: Path, training_config: dict,
                consensus_config: dict) -> None:
    task = config["spatial"]["GSE208253"]
    split = read_json(HERE / "configs" / "single_cell" / "GSE131984.json")
    source_x, source_y, _, source_genes, source_train, source_val, _ = source_data(
        HERE / task["source"], split,
    )
    counts = sparse.load_npz(HERE / task["counts"]).tocsr()
    genes = np.load((HERE / task["counts"]).parent / "genes.npy", allow_pickle=False)
    spots = pd.read_csv(HERE / task["spots"], dtype=str)
    if not np.array_equal(source_genes, genes) or counts.shape != (len(spots), len(genes)):
        raise ValueError("GSE208253 matrix does not match the palbociclib source panel.")
    normalized = normalize_panel_umi(counts.toarray())
    sections = spots["section"].drop_duplicates().tolist()
    print(f"\nGSE208253: {len(sections)} leave-one-section-out folds", flush=True)

    for held_section in sections:
        held = spots["section"].eq(held_section).to_numpy()
        adaptation = ~held
        target_transform = LowRankHurdleRankTransform(components=10, shrinkage=0.5).fit(normalized[adaptation])
        target_adapt = target_transform.transform(normalized[adaptation])
        target_eval = target_transform.transform(normalized[held])
        target_ids = (spots.loc[held, "section"] + ":" + spots.loc[held, "barcode"]).to_numpy()
        print(f"  held out {held_section}: adapt={adaptation.sum()}, evaluation={held.sum()}", flush=True)
        consensus = NeighborhoodConsensus(**consensus_config).fit(target_adapt)
        for seed in seeds:
            start = time.perf_counter()
            model, history = fit_transfer(
                source_x, source_y, source_train, source_val, target_adapt,
                seed, TransferSettings(**training_config), device,
            )
            adapt_logits = prediction_logits(model, torch.as_tensor(target_adapt, device=device))
            eval_logits = prediction_logits(model, torch.as_tensor(target_eval, device=device))
            adapt_probability = 1.0 / (1.0 + np.exp(-np.clip(adapt_logits, -30, 30)))
            eval_probability = 1.0 / (1.0 + np.exp(-np.clip(eval_logits, -30, 30)))
            adaptation_smoothed = consensus.smooth_reference(adapt_probability)
            adaptation_scores = consensus.query(target_adapt, adapt_probability, adaptation_smoothed)
            evaluation_scores = consensus.query(target_eval, eval_probability, adaptation_smoothed)
            source_val_auc = max(row["source_validation_auroc"] for row in history)
            out = output_root / "spatial" / "GSE208253" / "coral" / held_section / f"seed_{seed}.npz"
            save_run(out, target_ids, evaluation_scores, float(adaptation_scores.mean()),
                     float(adaptation_scores.std(ddof=1)), "coral", seed, source_val_auc,
                     "inductive_neighborhood_probability")
            pd.DataFrame(history).to_csv(out.with_name(f"seed_{seed}_history.csv"), index=False)
            print(f"    CORAL seed={seed}: source-val AUROC={source_val_auc:.3f}; {time.perf_counter()-start:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("all", "single-cell", "spatial"), default="all")
    parser.add_argument("--methods", choices=("coral",), default="coral", help=argparse.SUPPRESS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-root", type=Path, default=HERE / "results" / "domainwise_lhrt" / "predictions")
    args = parser.parse_args()
    config = read_json(HERE / "configs" / "transfer_experiment.json")
    method_config = read_json(HERE / "configs" / "dral_transfer.json")
    output_root = args.output_root if args.output_root.is_absolute() else HERE / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"device={device}; CORAL seeds={args.seeds}", flush=True)
    if args.scope in ("all", "single-cell"):
        run_single_cell(config, device, args.seeds, output_root,
                        method_config["training"], method_config["spatial_consensus"])
    if args.scope in ("all", "spatial"):
        run_spatial(config, device, args.seeds, output_root,
                    method_config["training"], method_config["spatial_consensus"])


if __name__ == "__main__":
    main()
