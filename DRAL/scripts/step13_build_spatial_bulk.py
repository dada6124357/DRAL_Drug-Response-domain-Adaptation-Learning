"""Build spatial panels using training detection rates and shared annotations."""
import gzip
import io

import h5py
import numpy as np
import pandas as pd

import config as cfg
from step01_extract_gdsc_assays import SPATIAL_DRUGS as DRUG_NAMES
import step02_build_bulk_panel as bulk
import step14_prepare_spatial_sections as spatial

MIN_FRACTION = 0.90


def spatial_symbols():
    # Read feature names from each assay. Panel selection uses no spot expression values.
    annotations = {}
    for dataset, _, raw in spatial.matrices():
        if dataset in annotations:
            continue
        with h5py.File(io.BytesIO(raw)) as file:
            f = file["matrix/features"]
            names = f["name"][:].astype(str)
            if dataset == "E-MTAB-11720":
                names = np.char.replace(names[f["genome"][:].astype(str) == "hg38"], "hg38_", "", count=1)
            annotations[dataset] = set(names)
        if len(annotations) == len(cfg.SECTIONS):
            break
    cfg.require(set(annotations) == set(cfg.SECTIONS), "Missing feature annotation")
    return set.intersection(*annotations.values())


def main():
    common = spatial_symbols()
    # Palbociclib candidates must also occur in the GSE131984 feature list.
    features = cfg.RAW / "GSE131984/raw/GSE131984_scRNA_counts.txt.gz"
    with gzip.open(features, "rt") as handle:
        next(handle)
        palbociclib = {line.split("\t", 1)[0] for line in handle}
    frames = {name: pd.read_csv(cfg.bulk_path(name).with_name("metadata.csv"), float_precision="round_trip")
              for name in cfg.SPATIAL_SOURCES.values()}
    gd, cc = bulk.expressions(frames)
    for drug, name in cfg.SPATIAL_SOURCES.items():
        source = cfg.bulk_path(name)
        frame = frames[name]
        rank = pd.read_csv(source.with_name("ranking.csv"), keep_default_na=False, float_precision="round_trip")
        symbols = common & palbociclib if drug == "Palbociclib" else common
        rank = rank.loc[rank.gene.isin(symbols)].copy()
        for platform, matrix, subset in [("GDSC", gd, frame.domain.ne("CCLE")),
                                          ("CCLE", cc, frame.domain.eq("CCLE"))]:
            ids = frame.loc[subset & frame.part.eq("train"), "key"]
            if len(ids):
                rates = (matrix.loc[rank.gene, ids] >= 1).mean(axis=1)
                rank[platform] = rank.gene.map(rates)
                rank = rank.loc[rank[platform] >= MIN_FRACTION].copy()
        cfg.require(len(rank) >= cfg.N_GENES and rank.abs_rho.is_monotonic_decreasing, drug)
        output = cfg.SPATIAL / "bulk" / drug
        bulk.save(name, frame, rank, gd, cc, cfg.read(source.with_name("calibration.json")), output=output)
        with np.load(source) as base, np.load(output / "source.npz") as data:
            for key in ("sample_ids", "train", "val", "test", "response_class", "continuous_response"):
                np.testing.assert_array_equal(data[key], base[key])
        print(drug, len(rank), "eligible genes,", cfg.N_GENES, "selected", flush=True)


if __name__ == "__main__":
    main()
