"""Read spatial counts and align section barcodes and coordinates."""
import hashlib
import io
import re
import tarfile
from pathlib import Path

from config import (N_GENES, SECTIONS, SPATIAL, SPATIAL_INFO, SPATIAL_RAW, SPATIAL_SOURCES,
                    spatial_bulk_path, read, require)
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

# Five SHH markers from Northcott et al., Fig. 1 (doi:10.1007/s00401-011-0899-7).
# Ten most upregulated OSCC genes from PMC8046867.
# Score each set by the unweighted mean of log1p counts per 10,000.
MARKERS = {
    "E-MTAB-11720": ("PDLIM3", "EYA1", "HHIP", "ATOH1", "SFRP1"),
    "GSE208253": ("MMP1", "MMP3", "CA9", "MMP10", "INHBA", "SPP1", "MMP13", "PTHLH", "CXCL10", "CXCL11"),
}

PROLIFERATION = ("MKI67", "TOP2A", "PCNA", "MCM2", "CCNB1")


def panel_from_h5(h5, expected, genes, xenograft):
    group = h5["matrix"]
    features = group["features"]
    symbols = features["name"][:].astype(str)
    hg = features["genome"][:].astype(str) == "hg38" if xenograft else np.ones(len(symbols), dtype=bool)
    if xenograft:
        symbols = np.char.replace(symbols, "hg38_", "", count=1)
    ids = pd.Index(group["barcodes"][:].astype(str))
    ix = ids.get_indexer(expected)
    if (ix < 0).any() or not ids.is_unique:
        raise ValueError("In-tissue coordinates and 10x barcodes do not agree.")
    full = sparse.csc_matrix((group["data"][:], group["indices"][:], group["indptr"][:]),
                             shape=tuple(group["shape"][:]))[:, ix]
    lookup = {g: i for i, g in enumerate(genes)}
    source, target = [], []
    for i, symbol in enumerate(symbols):
        if hg[i] and symbol in lookup:
            source.append(i)
            target.append(lookup[symbol])
    projection = sparse.csr_matrix((np.ones(len(source), dtype=np.float32), (target, source)),
                                   shape=(len(genes), len(symbols)))
    matrix = (projection @ full).T.tocsr()
    total = np.asarray(full[hg].sum(axis=0)).ravel()
    markers = {"human_umi": total}
    tissue = "E-MTAB-11720" if xenograft else "GSE208253"
    programs = {"proliferation": PROLIFERATION, "tumor_markers": MARKERS[tissue]}
    require(set(MARKERS[tissue]).issubset(symbols[hg]), f"Missing tumor markers: {tissue}")
    for name, program in programs.items():
        # Average fixed gene-level log counts; include zeros for missing markers.
        rates = []
        for symbol in program:
            counts = np.asarray(full[hg & (symbols == symbol)].sum(axis=0)).ravel()
            rates.append(np.log1p(10000 * counts / np.maximum(total, 1)))
        markers[name] = np.mean(rates, axis=0)
    return matrix, markers, {genes[i] for i in target}


def matrices():
    for section in SECTIONS["E-MTAB-11720"]:
        yield "E-MTAB-11720", section, (SPATIAL_RAW / "E_MTAB_11720" / f"{section}.h5").read_bytes()
    with tarfile.open(SPATIAL_RAW / "GSE208253_RAW.tar") as archive:
        for member in archive:
            match = re.fullmatch(r"GSM\d+_s(\d+)_filtered_feature_bc_matrix\.h5", Path(member.name).name)
            if match:
                yield "GSE208253", f"sample_{int(match[1])}", archive.extractfile(member).read()


def main():
    panels = {}
    for drug in SPATIAL_SOURCES:
        with np.load(spatial_bulk_path(drug)) as data:
            panels[drug] = data["genes"].astype(str)
        require(len(set(panels[drug])) == N_GENES, drug)
    # Project onto the union once and then restore each panel order. Missing genes retain zero columns.
    union = pd.Index(np.unique(np.concatenate(list(panels.values()))))
    records = []
    expected = {(ds, sec) for ds, sections in SECTIONS.items() for sec in sections}
    for ds, sec, raw in matrices():
        require((ds, sec) in expected, f"Duplicate or unknown section {ds} {sec}")
        expected.remove((ds, sec))
        folder = SPATIAL_INFO / "tissues" / ds.replace("-", "_") / sec
        meta = read(folder / "manifest.json")
        require(hashlib.sha256(raw).hexdigest() == meta["raw_matrix_sha256"], f"Matrix checksum mismatch for {sec}")
        coord = pd.read_csv(folder / "coordinates.csv")
        coord = coord.loc[coord.in_tissue.eq(1)].set_index("barcode", verify_integrity=True)
        require(len(coord) == meta["n_spots"], f"Coordinate count mismatch for {sec}")
        with h5py.File(io.BytesIO(raw)) as h5:
            matrix, markers, measured = panel_from_h5(h5, coord.index, union, ds == "E-MTAB-11720")
            require(matrix.shape[0] == len(h5["matrix/barcodes"]), sec)
        out = SPATIAL / "inputs" / ds / sec
        out.mkdir(parents=True, exist_ok=True)
        coord[["pixel_x", "pixel_y"]].assign(**markers).to_csv(out / "spots.csv")
        for drug, genes in panels.items():
            counts = matrix[:, union.get_indexer(genes)]
            sparse.save_npz(out / f"{drug}.npz", counts)
            records.append(dict(dataset=ds, section=sec, drug=drug, spots=len(coord),
                                panel_size=len(genes), measured_genes=len(set(genes) & measured),
                                zero_count_spots=int((counts.getnnz(axis=1) == 0).sum())))
        print(ds, sec, len(coord), flush=True)
    require(not expected, f"Missing sections {expected}")
    for drug, genes in panels.items():
        np.save(SPATIAL / "inputs" / f"{drug}_genes.npy", genes)
    pd.DataFrame(records).to_csv(SPATIAL / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
