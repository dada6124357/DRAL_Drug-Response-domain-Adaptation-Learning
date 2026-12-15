"""Annotation-free inputs, spot alignment and prediction receipts for the spatial models."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from run_coral_emtab11720 import SAMPLES as EMTAB_SAMPLES, load_sample

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 22, 33, 44, 55)
GSE_SECTIONS = tuple(f"sample_{index}" for index in range(1, 13))
GSE_PREDICTION_ROOT = ROOT / "results" / "domainwise_lhrt" / "predictions" / "spatial" / "GSE208253" / "coral"
EMTAB_PREDICTION_ROOT = ROOT / "results" / "coral_emtab11720" / "predictions"

def load_seed_scores(folder: Path, expected_ids: np.ndarray, score_key: str) -> np.ndarray:
    seed_scores = []
    expected_lookup = {value: index for index, value in enumerate(expected_ids.astype(str))}
    if len(expected_lookup) != len(expected_ids):
        raise ValueError(f"Duplicate expected spot IDs in {folder}.")
    for seed in SEEDS:
        path = folder / f"seed_{seed}.npz"
        with np.load(path, allow_pickle=False) as archive:
            ids = archive["ids"].astype(str)
            score = archive[score_key].astype(np.float64)
            labels_read = bool(archive["target_labels_read"].item())
        if labels_read:
            raise ValueError(f"Frozen predictions were marked as label-informed: {path}")
        if len(ids) != len(expected_ids) or set(ids) != set(expected_lookup) or score.shape != ids.shape or not np.isfinite(score).all():
            raise ValueError(f"Spot IDs do not match the prepared data in {path}.")
        order = np.fromiter((expected_lookup[value] for value in ids), dtype=np.int64)
        aligned = np.empty_like(score)
        aligned[order] = score
        seed_scores.append(aligned)
    return np.mean(np.vstack(seed_scores), axis=0)


def tissue_coordinates(dataset, section):
    tissue = ROOT.parent / "paper_results/spatial_stage/tissues" / dataset / section
    manifest = json.loads((tissue / "manifest.json").read_text(encoding="utf-8"))
    shared = manifest.get("shared_files", {}).get("coordinates.csv")
    table = pd.read_csv(ROOT.parent / shared if shared else tissue / "coordinates.csv")
    return table.loc[table.in_tissue.eq(1)].set_index("barcode", verify_integrity=True)


def read_gse_coordinates(section, barcodes):
    return tissue_coordinates("GSE208253", section).loc[barcodes, ["pixel_y", "pixel_x"]].to_numpy()


def sections(genes, oral_seeds=GSE_PREDICTION_ROOT, xenograft_seeds=EMTAB_PREDICTION_ROOT):
    folder = ROOT / "data/spatial_prepared/GSE208253"
    if not np.array_equal(np.load(folder / "genes.npy").astype(str), genes):
        raise ValueError("GSE208253 panel order differs from the bulk source.")
    matrix = sparse.load_npz(folder / "panel_counts.npz").tocsr()
    spots = pd.read_csv(folder / "spots.csv", dtype=str)
    for section in GSE_SECTIONS:
        local = spots.section.eq(section).to_numpy()
        barcodes = spots.barcode[local].to_numpy()
        ids = (spots.section[local] + ":" + spots.barcode[local]).to_numpy()
        yield "GSE208253", section, ids, matrix[local].toarray(), read_gse_coordinates(section, barcodes), oral_seeds / section
    for section in EMTAB_SAMPLES:
        ids, counts = load_sample(section, genes, raw_counts=True)
        coords = tissue_coordinates("E_MTAB_11720", section).reset_index()
        coords = coords.loc[coords.in_tissue.eq(1)]
        if not np.array_equal(ids, (section + ":" + coords.barcode).to_numpy()):
            raise ValueError("Coordinate IDs must match count IDs.")
        yield "E-MTAB-11720", section, ids, counts, coords[["pixel_y", "pixel_x"]].to_numpy(), xenograft_seeds / section


def freeze(frame, out):
    if frame.duplicated(["dataset", "section", "barcode"]).any():
        raise ValueError("Duplicate predictions.")
    numeric = frame.select_dtypes(include=np.number).to_numpy()
    if not np.isfinite(numeric).all() or numeric.min() < -1e-6 or numeric.max() > 1 + 1e-6:
        raise ValueError("Non-finite or out-of-range scores.")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "predictions.csv.gz"
    frame.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    receipt = {"rows": len(frame), "sections": int(frame.groupby(["dataset", "section"]).ngroups),
               "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "seeds": [11,22,33,44,55], "seed_ensemble": "mean of five frozen DRAL+CORAL class-1 probabilities",
               "threshold": 0.5, "target_annotation_inputs": [], "all_in_tissue_spots_scored": True,
               "score_columns": frame.columns[3:].tolist()}
    (out / "prediction_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
