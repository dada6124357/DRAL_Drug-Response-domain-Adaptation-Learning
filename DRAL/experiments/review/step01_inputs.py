"""Extract unranked expressed features and the pooled-rank control, retaining locked cell IDs."""

from common import cfg, np, pd, CACHE
import step02_build_bulk_panel as bulk
from step03_prepare_single_cells import matrices


def pooled(frame, gd, genes):
    rows = frame[frame.part.eq("train") & frame.domain.ne("CCLE")]
    # A single intercept replaces the set of cancer-type indicators.
    flat = frame.copy()
    flat["cancer"] = "all"
    rank = bulk.partial_ranking(flat, gd, genes)
    assert len(rows) and rank.gene.is_unique
    return rank


def build(acc, frame, gd, cc):
    source = cfg.bulk_path(acc)
    candidates = bulk.candidate_genes(frame, gd, cc)
    with np.load(source) as ref:
        original = ref["genes"]
        np.testing.assert_array_equal(
            bulk.partial_ranking(frame, gd, candidates).gene[: cfg.N_GENES], original
        )
        ids = ref["sample_ids"]
        y = ref["response_class"]
        tr, va = ref["train"], ref["val"]
    rank = pooled(frame, gd, candidates)
    bulk.save(
        acc, frame, rank, gd, cc, cfg.read(source.with_name("calibration.json")), output=CACHE / acc
    )
    new = rank.gene[: cfg.N_GENES].to_numpy(str)
    cc_mask = frame.domain.eq("CCLE")
    # The broad input has no drug ranking and no DRAL detection threshold.
    symbols = gd.index if not cc_mask.any() else gd.index.intersection(cc.index)
    features = pd.Index(sorted(symbols))
    arr = np.zeros((len(frame), len(features)), dtype="float32")
    for mat, mask in [(gd, ~cc_mask), (cc, cc_mask)]:
        if mask.any():
            arr[mask] = mat.loc[features, frame.loc[mask, "key"]].to_numpy().T
    ix = features.get_indexer(new)
    orig_ix = features.get_indexer(original)
    assert min(ix.min(), orig_ix.min()) >= 0
    assert np.array_equal(arr[:, orig_ix], np.load(source)["expression_as_archived"])
    assert np.array_equal(arr[:, ix], np.load(CACHE / acc / "source.npz")["expression_as_archived"])
    print(acc, len(features), "overlap", len(set(new) & set(original)))
    np.savez(
        CACHE / (acc + "_source.npz"),
        genes=features.to_numpy(str),
        x=arr,
        y=y,
        tr=tr,
        va=va,
        ids=ids,
    )
    for task, (x, _, cellids) in matrices(acc, features.to_numpy(str)):
        with np.load(cfg.INPUTS / task / "expression.npz") as old:
            assert np.array_equal(old["cell_ids"], cellids)
            np.testing.assert_allclose(x[:, orig_ix], old["expression_as_archived"], atol=1e-6)
        np.savez(
            CACHE / (task + "_pooled.npz"),
            genes=new,
            cell_ids=cellids,
            expression_as_archived=x[:, ix],
        )
        np.savez_compressed(CACHE / (task + ".npz"), genes=features.to_numpy(str), ids=cellids, x=x)
        print(task, x.shape, flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    frames = {
        acc: pd.read_csv(
            cfg.bulk_path(acc).with_name("metadata.csv"),
            float_precision="round_trip",
            keep_default_na=False,
        )
        for acc in cfg.DRUGS
    }
    gd, cc = bulk.expressions(frames)
    for acc, frame in frames.items():
        build(acc, frame, gd, cc)
