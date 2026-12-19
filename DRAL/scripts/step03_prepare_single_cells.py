"""Read single-cell counts and separate adaptation cells from evaluation cells."""
import gzip
import tarfile

from config import (ANNOTATIONS, CELL_SEED, DRUGS, INPUTS, LINES, N_GENES, RAW,
                    TASKS, bulk_path, read, require, write)
import numpy as np
import pandas as pd
from scipy import sparse


def primary(acc, panel):
    # Use full library sizes for normalization and sum counts for repeated gene symbols.
    labels = pd.read_csv(ANNOTATIONS / f"{acc}.csv")
    if acc == "GSE131984":
        folder = RAW / acc / "raw"
        meta = pd.read_csv(folder / "GSE131984_scRNA_metadata.txt.gz", sep="\t", index_col=0)
        with gzip.open(folder / "GSE131984_scRNA_counts.txt.gz", "rt") as handle:
            barcodes = handle.readline().strip().split("\t")
            require(meta.index.is_unique and set(meta.index) == set(barcodes)
                    and len(meta) == len(barcodes), "GSE131984 barcodes")
            meta = meta.loc[barcodes]
            symbols, blocks = [], []
            for number, line in enumerate(handle, start=2):
                symbol, values = line.rstrip("\r\n").split("\t", 1)
                counts = np.fromstring(values, dtype=np.int32, sep="\t")
                require(len(counts) == len(barcodes) and counts.min() >= 0, f"Invalid count row {number}")
                symbols.append(symbol)
                blocks.append(sparse.csr_matrix(counts))
        raw = sparse.vstack(blocks, format="csc").T
        idx = meta.index.get_indexer(labels.barcode)
        require(np.array_equal(meta.iloc[idx]["orig.ident"], labels.library), "Library mismatch")
        truth = labels.library.map({"Pre": 1, "DMSO": 1, "Pal": 0})
    else:
        import rdata
        obj = rdata.read_rda(RAW / acc / "GSE163836_IBC_sc10x_raw_counts.RData.gz")["rawCounts"]
        raw = sparse.csc_matrix((obj.x, obj.i, obj.p), shape=tuple(obj.Dim)).T
        symbols, barcodes = obj.Dimnames
        idx = pd.Index(barcodes).get_indexer(labels.cell_id)
        truth = labels.gsm.map({"GSM4988075": 1, "GSM4988077": 0})
        require(np.array_equal(labels.cell_id.str.startswith("sample_10_"), truth), "Library mismatch")
    require(np.array_equal(truth, labels.truth), acc + " group labels")
    require((idx >= 0).all() and len(set(idx)) == len(idx), acc + " missing cells")
    counts = raw[idx, :]
    total = np.asarray(counts.sum(axis=1), float).ravel()
    require(total.min() > 0, acc + " empty library")
    mapping = pd.Index(panel).get_indexer(symbols)
    valid = np.flatnonzero(mapping >= 0)
    link = sparse.csr_matrix((np.ones(len(valid)), (valid, mapping[valid])), shape=(len(symbols), len(panel)))
    x = np.log1p((counts @ link).toarray() * 10000 / total[:, None])
    return x.astype(np.float32), labels.truth.to_numpy(), labels.cell_id.to_numpy(str)


def prostate(panel):
    # Read parental and resistant samples in GEO order for each cell line.
    blocks = [("DU145", 4161452, 72), ("PC3", 4161596, 90)]
    with tarfile.open(RAW / "GSE140440/GSE140440_RAW.tar") as archive:
        files = {m.name.split("_")[0]: m for m in archive.getmembers() if m.isfile()}
        require(len(files) == 324, "GSE140440 sample count")
        for line, first, per_group in blocks:
            ids = np.array([f"GSM{i}" for i in range(first, first + 2 * per_group)])
            y = np.repeat([1, 0], per_group)
            rows = []
            for gsm in ids:
                with gzip.open(archive.extractfile(files[gsm]), "rt") as handle:
                    raw = pd.read_csv(handle, sep="\t", names=["symbol", "count"], keep_default_na=False)
                total = raw["count"].sum()
                require(total > 0 and raw["count"].min() >= 0, gsm)
                symbols = raw.symbol.str.split("|", regex=False).str[-1]
                idx = pd.Index(panel).get_indexer(symbols)
                keep = idx >= 0
                count = np.bincount(idx[keep], weights=raw["count"].to_numpy()[keep], minlength=len(panel))
                rows.append(np.log1p(1e4 * count / total))
            yield "GSE140440_" + line, (np.asarray(rows, dtype=np.float32), y, ids)


def breast_pair(archive, line, first, genes):
    # Sample up to 1,000 cells per condition before filtering libraries below 500 UMIs.
    rng = np.random.default_rng(CELL_SEED)
    column = {gene: i for i, gene in enumerate(genes)}
    matrices, labels, ids = [], [], []
    for gsm, condition, truth in [(first + 1, "PDS", 1), (first, "PDR", 0)]:
        name = f"GSM{gsm}_{line}_{condition}.dge.txt.gz"
        with gzip.open(archive.extractfile(name), "rt") as handle:
            cells = handle.readline().strip().split("\t")[1:]
            keep = np.arange(len(cells))
            if len(cells) > 1000:
                keep = np.sort(rng.choice(len(cells), size=1000, replace=False))
            matrix = np.zeros((len(keep), len(genes)), dtype=np.float32)
            totals = np.zeros(len(keep), dtype=np.float64)
            for row in handle:
                fields = row.rstrip("\n").split("\t")
                counts = np.array([float(fields[i + 1]) for i in keep], dtype=np.float64)
                totals += counts
                if fields[0] in column:
                    matrix[:, column[fields[0]]] = counts
        passed = totals >= 500
        values = np.log1p(matrix[passed] / totals[passed, None] * 1e4)
        matrices.append(values.astype(np.float32))
        labels.append(np.full(passed.sum(), truth, dtype=np.int64))
        ids.extend(f"{condition}_{cells[i]}" for i in keep[passed])
    return np.vstack(matrices), np.concatenate(labels), np.asarray(ids, dtype=str)


def matrices(acc, genes):
    if acc == "GSE140440":
        yield from prostate(genes)
    elif acc == "GSE298567":
        with tarfile.open(RAW / acc / "GSE298567_RAW.tar") as archive:
            for i, line in enumerate(LINES):
                yield f"{acc}_{line}", breast_pair(archive, line, 9017402 + 2 * i, genes)
    else:
        yield acc, primary(acc, genes)


def partition(task, labels):
    # Preserve the two fixed partitions. For other tasks, reserve 20% of each class.
    if task in ("GSE131984", "GSE163836"):
        return read(ANNOTATIONS / f"{task}.json")
    rng = np.random.default_rng(CELL_SEED)
    adapt, evaluation = [], []
    for code in (0, 1):
        indices = np.flatnonzero(labels == code)
        rng.shuffle(indices)
        end = max(1, round(len(indices) * 0.2))
        adapt.extend(indices[end:])
        evaluation.extend(indices[:end])
    return dict(target_adaptation=np.sort(adapt).tolist(),
                target_evaluation=np.sort(evaluation).tolist(), target_unused_holdout=[])


def main():
    completed = []
    for acc in DRUGS:
        with np.load(bulk_path(acc)) as source:
            genes = source["genes"]
        source_split = read(bulk_path(acc).parent / "split.json")
        for task, (x, y, ids) in matrices(acc, genes):
            target = partition(task, y)
            ev = target["target_evaluation"]
            require(sorted(sum(target.values(), [])) == list(range(len(ids))), task + " split")
            require(len(set(ids)) == len(ids) == len(y) and set(y[ev]) == {0, 1}, task)
            require(x.shape == (len(ids), N_GENES) and np.isfinite(x).all() and x.min() >= 0, task)
            folder = INPUTS / task
            write(folder / "split.json", {**source_split, **target})
            np.savez(folder / "expression.npz", genes=genes, cell_ids=ids,
                     expression_as_archived=np.ascontiguousarray(x))
            pd.DataFrame({"cell_id": ids[ev], "truth": y[ev]}).to_csv(folder / "labels.csv", index=False)
            print(task, "cells", len(ids), "evaluation", len(ev), flush=True)
            completed.append(task)
    require(completed == TASKS, "Missing tasks")


if __name__ == "__main__":
    main()
