"""Run CORAL transfer on E-MTAB-11720 without reading its annotations."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from domain_lhrt import LowRankHurdleRankTransform
from dral_transfer_model import TransferSettings, fit_transfer, prediction_logits
from run_dral_transfer import HERE, read_json, save_run, source_data
from spatial_consensus import NeighborhoodConsensus
from panel_normalization import normalize_panel_umi


DEFAULT_SEEDS = [11, 22, 33, 44, 55]
SAMPLES = ("A1", "B1", "C1", "D1")


def load_sample(sample: str, source_genes: np.ndarray, *, raw_counts: bool = False) -> tuple[np.ndarray, np.ndarray]:
    folder = HERE / "data/spatial_prepared/E_MTAB_11720" / sample
    genes = np.load(HERE / "data/spatial_prepared/GSE208253/genes.npy", allow_pickle=False)
    if not np.array_equal(genes, source_genes):
        raise ValueError("Spatial input panel differs from the drug panel.")
    barcodes = np.load(folder / "barcodes.npy", allow_pickle=False)
    counts = sparse.load_npz(folder / "panel_counts.npz").toarray().astype(np.float32)
    if counts.shape != (len(barcodes), len(genes)):
        raise ValueError("Expression dimensions do not match the frozen panel.")
    ids = np.asarray([sample + ":" + b for b in barcodes])
    return ids, counts if raw_counts else normalize_panel_umi(counts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-root", type=Path, default=HERE / "results" / "coral_emtab11720" / "predictions")
    args = parser.parse_args()

    experiment = read_json(HERE / "configs" / "transfer_experiment.json")
    method_config = read_json(HERE / "configs" / "dral_transfer.json")
    task = experiment["spatial"]["GSE208253"]
    split = read_json(HERE / "configs" / "single_cell" / "GSE131984.json")
    source_x, source_y, source_ids, source_genes, source_train, source_validation, source_test = source_data(
        HERE / task["source"], split,
    )
    source_genes = np.asarray(source_genes).astype(str)

    sample_ids: dict[str, np.ndarray] = {}
    sample_values: dict[str, np.ndarray] = {}
    for sample in SAMPLES:
        ids, values = load_sample(sample, source_genes)
        sample_ids[sample] = ids
        sample_values[sample] = values
        print(f"Loaded {sample}: {len(ids)} in-tissue spots, {values.shape[1]} matched hg38 genes", flush=True)

    seed_rows = []
    output_root = args.output_root if args.output_root.is_absolute() else HERE / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    for held_sample in SAMPLES:
        adaptation_samples = [sample for sample in SAMPLES if sample != held_sample]
        adaptation_values = np.concatenate([sample_values[sample] for sample in adaptation_samples], axis=0)
        evaluation_values = sample_values[held_sample]
        evaluation_ids = sample_ids[held_sample]
        target_transform = LowRankHurdleRankTransform(components=10, shrinkage=0.5).fit(adaptation_values)
        target_adapt = target_transform.transform(adaptation_values)
        target_eval = target_transform.transform(evaluation_values)
        consensus_config = method_config["spatial_consensus"]
        consensus = NeighborhoodConsensus(**consensus_config).fit(target_adapt)
        print(
            f"\nHeld out {held_sample}: adapt={len(adaptation_values)} across {adaptation_samples}; "
            f"evaluation={len(evaluation_values)}",
            flush=True,
        )

        for seed in args.seeds:
            start = time.perf_counter()
            model, history = fit_transfer(
                source_x,
                source_y,
                source_train,
                source_validation,
                target_adapt,
                seed,
                TransferSettings(**method_config["training"]),
                device,
            )
            adaptation_logits = prediction_logits(model, torch.as_tensor(target_adapt, device=device))
            evaluation_logits = prediction_logits(model, torch.as_tensor(target_eval, device=device))
            adaptation_probability = 1.0 / (1.0 + np.exp(-np.clip(adaptation_logits, -30, 30)))
            evaluation_probability = 1.0 / (1.0 + np.exp(-np.clip(evaluation_logits, -30, 30)))
            adaptation_smoothed = consensus.smooth_reference(adaptation_probability)
            adaptation_scores = consensus.query(target_adapt, adaptation_probability, adaptation_smoothed)
            evaluation_scores = consensus.query(target_eval, evaluation_probability, adaptation_smoothed)
            source_validation_auc = max(row["source_validation_auroc"] for row in history)
            out = output_root / held_sample / f"seed_{seed}.npz"
            save_run(
                out,
                evaluation_ids,
                evaluation_scores,
                float(adaptation_scores.mean()),
                float(adaptation_scores.std(ddof=1)),
                "coral",
                seed,
                source_validation_auc,
                "inductive_neighborhood_probability",
            )
            pd.DataFrame(history).to_csv(out.with_name(f"seed_{seed}_history.csv"), index=False)
            seed_rows.append({
                "held_out_sample": held_sample,
                "seed": seed,
                "n_adaptation_spots": len(adaptation_values),
                "n_evaluation_spots": len(evaluation_values),
                "source_validation_auroc": source_validation_auc,
                "target_labels_read": False,
            })
            print(
                f"  seed={seed}: source-val AUROC={source_validation_auc:.3f}; "
                f"{time.perf_counter() - start:.1f}s",
                flush=True,
            )

    pd.DataFrame(seed_rows).to_csv(output_root.parent / "training_runs.csv", index=False)
    protocol = {
        "dataset": "E-MTAB-11720",
        "method": "CORAL",
        "source": "GDSC+CCLE palbociclib response panel",
        "source_split": "GSE131984 palbociclib source train/validation/test split",
        "target_features": "1,000 source-panel symbols matched exactly to hg38 features",
        "target_transform": "panel UMI normalization to 10,000, then fold-specific low-rank hurdle rank transform",
        "validation": "leave-one-section-out across A1, B1, C1, and D1; held-out section is scored against an unlabeled adaptation reference formed from the other three sections",
        "neighborhood": "30-neighbor expression-PCA consensus; parameters copied from dral_transfer.json",
        "seeds": list(args.seeds),
        "target_treatment_or_species_labels_read_during_fitting": False,
        "target_pathology_or_drug_response_labels_available": False,
        "device": str(device),
        "source_test_indices_loaded_but_not_used_for_checkpoint_selection": len(source_test),
        "source_ids_loaded_for_provenance_only": len(source_ids),
    }
    (output_root.parent / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"\nSaved predictions and protocol under {output_root.parent}", flush=True)


if __name__ == "__main__":
    main()
