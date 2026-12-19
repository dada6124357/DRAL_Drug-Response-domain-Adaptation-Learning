"""Hold out each subject, then fit and score the spatial transfer model."""
import argparse
import hashlib
import time
from pathlib import Path

from config import (CONSENSUS, PATIENT_MAP, PROJECT, SECTIONS, SEEDS, SPATIAL, SPATIAL_SOURCES,
                    TRAINING, load_patients, spatial_bulk_path, read, require, write)
from step04_train_dral import (LowRankHurdleRankTransform, NeighborhoodConsensus, TransferSettings,
                               fit_transfer, prediction_logits, source_data)
from panel_normalization import normalize_panel_umi
from spatial_graph_refinement import local_data
from spatial_response_context import ResponseContext, panel_fractions, reference_tails
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
import torch

INPUT = SPATIAL / "inputs"
FOLDS = SPATIAL / "folds"

PATIENTS = load_patients()


def held_sections(dataset, section):
    if dataset == "GSE208253":
        return [s for s in SECTIONS[dataset] if PATIENTS[s] == PATIENTS[section]]
    return [section]


def adaptation_sections(dataset, section):
    held = held_sections(dataset, section)
    return [s for s in SECTIONS[dataset] if s not in held]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(dataset, drug):
    source = spatial_bulk_path(drug)
    files = [source, source.with_name("split.json"), INPUT / f"{drug}_genes.npy",
             Path(__file__), Path(__file__).with_name("step04_train_dral.py"),
             Path(__file__).with_name("config.py"), *sorted((PROJECT / "src/dral").glob("*.py"))]
    if dataset == "GSE208253":
        files.append(PATIENT_MAP)
    for sec in SECTIONS[dataset]:
        files.extend([INPUT / dataset / sec / "spots.csv", INPUT / dataset / sec / f"{drug}.npz"])
    return hashlib.sha256("".join(digest(p) for p in files).encode()).hexdigest()


def load_cohort(dataset, drug):
    cohort = {}
    for sec in SECTIONS[dataset]:
        folder = INPUT / dataset / sec
        coord = pd.read_csv(folder / "spots.csv", index_col="barcode", usecols=["barcode", "pixel_y", "pixel_x"])
        counts = sparse.load_npz(folder / f"{drug}.npz")
        require(coord.index.is_unique and len(coord) == counts.shape[0], sec)
        cohort[sec] = coord, counts
    return cohort


def prepare_fold(cohort, peers, held):
    # Stack the reference first, followed by all sections of the held-out subject.
    sections = peers + held
    mat = sparse.vstack([cohort[p][1] for p in sections], format="csr")
    mat = normalize_panel_umi(mat.toarray())
    cuts = np.cumsum([0, *[len(cohort[p][0]) for p in sections]])
    n = int(cuts[len(peers)])
    tf = LowRankHurdleRankTransform().fit(mat[:n])
    ta, ev = tf.transform(mat[:n]), tf.transform(mat[n:])
    del mat, tf
    graph = NeighborhoodConsensus(**CONSENSUS).fit(ta)
    lookup = []
    for values in (ta, ev):
        distances, indices = graph.search.kneighbors(graph.pca.transform(values))
        lookup.append((graph._weights(distances), indices))

    def query(raw, ref, slot):
        weights, indices = lookup[slot]
        rate = graph.neighbor_weight
        return np.clip((1.0 - rate) * raw + rate * (weights * ref[indices]).sum(axis=1), 0.0, 1.0)

    return ta, ev, cuts, graph, query


def train_ensemble(source, fold, device):
    values, y, _, _, tr, va, _ = source
    ta, ev, _, graph, query = fold
    settings = TransferSettings(**TRAINING)
    ta_t, ev_t = torch.as_tensor(ta, device=device), torch.as_tensor(ev, device=device)
    scores = []
    checkpoints = []
    for seed in SEEDS:
        model, hist = fit_transfer(values, y, tr, va, ta, seed, settings, device)
        ap = expit(np.clip(prediction_logits(model, ta_t), -30, 30))
        ep = expit(np.clip(prediction_logits(model, ev_t), -30, 30))
        ref = graph.smooth_reference(ap)
        scores.append(np.r_[query(ap, ref, 0), query(ep, ref, 1)])
        checkpoints.append({"seed": seed, "source_validation_AUROC": max(h["source_validation_auroc"] for h in hist)})
    ensemble = np.array(scores).mean(axis=0)
    return ensemble, checkpoints


def score_sections(cohort, peers, held, cuts, ensemble):
    profiles = []
    context = None
    for section, lo, hi in zip(peers + held, cuts[:-1], cuts[1:], strict=True):
        coord, counts = cohort[section]
        xy = coord[["pixel_y", "pixel_x"]].to_numpy()
        logits, local = local_data(counts.toarray(), xy, ensemble[lo:hi])
        fractions = panel_fractions(logits)
        if section in peers:
            profiles.append(reference_tails(fractions, local))
            continue
        # Smooth each section separately and estimate the response contrast from reference sections only.
        if context is None:
            context = ResponseContext.fit(profiles)
        scores = coord.assign(raw_ensemble=ensemble[lo:hi], local_score=local,
                              spatial_score=context.predict(fractions, local))
        require(scores.spatial_score.between(0, 1).all(), "Spatial score outside [0, 1]")
        yield section, scores


def complete(path, signature):
    receipt = path.with_suffix(".json")
    if not path.exists() or not receipt.exists():
        return False
    info = read(receipt)
    reference = path.with_suffix(".npz")
    return (info["inputs"] == signature and digest(path) == info["sha256"]
            and reference.exists() and digest(reference) == info.get("reference_sha256"))


def save_section(dataset, drug, section, scores, adaptation, cuts, checkpoints, signature):
    held = held_sections(dataset, section)
    peers = adaptation_sections(dataset, section)
    path = FOLDS / dataset / section / f"{drug}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(path)
    reference = path.with_suffix(".npz")
    np.savez_compressed(reference, adaptation=adaptation, cuts=np.append(cuts, len(adaptation) + len(scores)),
                        sections=peers + [section])
    write(path.with_suffix(".json"), dict(dataset=dataset, section=section, method=drug,
          held_sections=held, adaptation_sections=peers, seeds=checkpoints, inputs=signature,
          sha256=digest(path), reference_sha256=digest(reference),
          rows=len(scores), target_labels_read=False))


def train_cohort(dataset, drug, source, device, force):
    cohort = load_cohort(dataset, drug)
    signature = fingerprint(dataset, drug)
    for section in cohort:
        held = held_sections(dataset, section)
        if section != held[0]:
            continue
        if not force and all(complete(FOLDS / dataset / sec / f"{drug}.csv", signature) for sec in held):
            continue
        peers = adaptation_sections(dataset, section)
        start = time.perf_counter()
        print(dataset, held, drug, "preparing", flush=True)
        fold = prepare_fold(cohort, peers, held)
        ensemble, checkpoints = train_ensemble(source, fold, device)
        cuts = fold[2]
        del fold
        ref_cuts = cuts[:len(peers) + 1]
        for sec, scores in score_sections(cohort, peers, held, cuts, ensemble):
            save_section(dataset, drug, sec, scores, ensemble[:ref_cuts[-1]], ref_cuts, checkpoints, signature)
        print(dataset, held, drug, f"{time.perf_counter()-start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--drug", choices=SPATIAL_SOURCES, nargs="+", default=list(SPATIAL_SOURCES))
    parser.add_argument("--dataset", choices=SECTIONS, nargs="+", default=list(SECTIONS))
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device, SEEDS, flush=True)
    for drug in args.drug:
        path = spatial_bulk_path(drug)
        source = source_data(path, read(path.with_name("split.json")))
        require(np.array_equal(source[3], np.load(INPUT / f"{drug}_genes.npy")), f"Gene order mismatch for {drug}")
        for dataset in args.dataset:
            train_cohort(dataset, drug, source, device, args.force)


if __name__ == "__main__":
    main()
