"""Hold labels, seed, partitions, architecture and checkpoint selection fixed."""

from common import cfg, np, torch, DEVICE, CACHE, save, scorepath
from step04_train_dral import (
    source_data,
    LowRankHurdleRankTransform,
    NeighborhoodConsensus,
    TransferSettings,
    fit_transfer,
    prediction_logits,
)
from sklearn.preprocessing import MinMaxScaler
import time
import sys


def one(task, variant):
    started = time.time()
    split = cfg.read(cfg.INPUTS / task / "split.json")
    acc = task.split("_")[0]
    path = cfg.bulk_path(acc)
    target = cfg.INPUTS / task / "expression.npz"
    settings = cfg.TRAINING.copy()
    if variant == "Pooled":
        path = CACHE / acc / "source.npz"
        target = CACHE / (task + "_pooled.npz")
    if variant == "NoRank":
        settings["ranking_weight"] = 0.0
    ad = split["target_adaptation"]
    ev = split["target_evaluation"]
    with np.load(target) as t:
        x, ids, genes = t["expression_as_archived"], t["cell_ids"], t["genes"]
    if variant == "NoLHRT":
        with np.load(path) as src:
            sx = src["expression_as_archived"]
            y, train, val = src["response_class"], src["train"], src["val"]
            cc = np.char.startswith(src["sample_ids"], "CCLE.")
            sg = src["genes"]
        for flag in np.unique(cc):
            ix = train[cc[train] == flag]
            sx[cc == flag] = MinMaxScaler(clip=True).fit(sx[ix]).transform(sx[cc == flag])
        tf = MinMaxScaler(clip=True).fit(x[ad])
    else:
        sx, y, _, sg, train, val, _ = source_data(path, split)
        tf = LowRankHurdleRankTransform(10, 0.5).fit(x[ad])
    assert np.array_equal(genes, sg)
    a, e = tf.transform(x[ad]), tf.transform(x[ev])
    graph = NeighborhoodConsensus(**cfg.CONSENSUS).fit(a)
    for seed in cfg.SEEDS:
        if scorepath(task, variant, seed).exists():
            continue
        model, hist = fit_transfer(sx, y, train, val, a, seed, TransferSettings(**settings), DEVICE)

        def prob(mat):
            logits = prediction_logits(model, torch.as_tensor(mat, device=DEVICE))
            return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))

        ap, ep = prob(a), prob(e)
        ref = graph.smooth_reference(ap)
        av = graph.query(a, ap, ref)
        es = graph.query(e, ep, ref)
        if variant == "DRAL":
            orig = np.load(cfg.PREDICTIONS / task / f"seed_{seed}.npz")
            assert np.array_equal(orig["ids"], ids[ev])
            print("Full replay max error", np.max(abs(es - orig["score"])))
        save(
            task,
            variant,
            seed,
            ids[ev],
            es,
            av,
            raw=ep,
            ad_raw=ap,
            auc=max(z["source_validation_auroc"] for z in hist),
        )
        print(task, variant, seed, round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    methods = ["DRAL", "NoRank", "NoLHRT", "Pooled"]
    for method in sys.argv[1:] or methods:
        if method not in methods:
            raise ValueError(f"Unknown variant {method!r}. Choose from {methods}.")
        for case in cfg.TASKS:
            if not all(scorepath(case, method, seed).exists() for seed in cfg.SEEDS):
                one(case, method)
