"""scDEAL DAE and Louvain/MMD workflow with independent input spaces and locked splits."""

import copy
import time
import random
from common import cfg, arrays, save, scorepath, np, pd, DEVICE, torch, CACHE
from step06_train_scdeal import models, sampling, mmd_loss, seed_all, predict, opt_sched
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from scipy.spatial.distance import cdist
import igraph

OUT = CACHE / "scdeal"
EPOCHS = 200


def hvgs(x):
    # Scanpy Seurat flavor. Dispersion on unlogged CP10K, 20 mean bins.
    values = np.expm1(x[:, (x > 0).sum(0) >= 3].astype(float))
    mean = values.mean(0)
    var = values.var(0, ddof=1)
    m = np.log1p(mean)
    dispersion = pd.Series(np.log(np.where(var > 0, var, np.nan) / mean))
    bins = dispersion.groupby(pd.cut(m, 20), observed=True)
    sd = bins.transform("std")
    z = (dispersion - bins.transform("mean")) / sd
    z[sd.isna() & dispersion.notna()] = 1
    return np.flatnonzero((x > 0).sum(0) >= 3)[(m > 0.0125) & (m < 6) & (z.values > 0)]


def tensor(x):
    return torch.as_tensor(x, device=DEVICE)


def batches(data):
    return torch.randperm(len(data[0]), device=DEVICE).split(200)


def cluster_loss(rep, x):
    # Preserve upstream distance indexing and NetworkX insertion order.
    dist = cdist(rep.detach().cpu().numpy(), rep.detach().cpu().numpy())
    n = len(x)
    neighbours = dist.argsort(0)[:10].T
    i = np.repeat(np.arange(n), 10)
    j = neighbours.reshape(-1)
    order = np.unique(np.column_stack([i, j]).ravel(), return_index=True)[1].argsort()
    mat = np.zeros_like(dist)
    weights = dist[:, :10].ravel()
    mat[i, j] = weights
    mat[j, i] = weights
    both = np.triu((mat != 0) & (mat.T != 0), 1)
    directed = np.zeros_like(dist)
    directed[i, j] = weights
    # The last insertion of each undirected edge determines its weight.
    mat = np.where((directed.T != 0) & both, directed.T, mat)
    mat = np.triu(mat, 1)
    mat = mat + mat.T
    u, v = np.triu(mat[np.ix_(order, order)], 1).nonzero()
    g = igraph.Graph(n=n, edges=list(zip(u.tolist(), v.tolist())), directed=False)
    groups = g.community_multilevel(weights=mat[order[u], order[v]].tolist())
    features = F.normalize(x, dim=1)
    loss = x.new_zeros(())
    for indices in groups:
        k = len(indices)
        total = features[indices].sum(0)
        loss = loss + (k * k - total.square().sum()) / (2 * (2 * k * k - k))
    return loss


def fit(model, parts, mode, source=None):
    trainable = model.target_model if source else model
    opt, sch = opt_sched(trainable, 0.01)
    best = float("inf")
    for epoch in range(EPOCHS):
        for phase, (x, y) in enumerate(parts):
            train = phase == 0
            model.train(train)
            idx = batches((x, y))
            losses = []
            with torch.set_grad_enabled(train):
                if source:
                    sx, sy = source[phase]
                    si = batches((sx, sy))
                    batches_used = [(idx[j % len(idx)], ii) for j, ii in enumerate(si)]
                else:
                    batches_used = [(ix, None) for ix in idx]
                for ix, ii in batches_used:
                    if source:
                        n = min(len(ix), len(ii))
                        if n < 10:
                            continue
                        target = x[ix[:n]]
                        logits, s, t = model(sx[ii[:n]], target)
                        loss = F.cross_entropy(logits, sy[ii[:n]]) + 0.25 * mmd_loss(s, t, 1000)
                        with torch.no_grad():
                            cluster = cluster_loss(model.target_model.encoder(target), target)
                        loss = loss + cluster
                    elif mode == "dae":
                        z = x[ix]
                        z.masked_fill_(torch.rand_like(z) < 0.2, 0)
                        loss = F.mse_loss(model(z), z)
                    else:
                        loss = F.cross_entropy(model(x[ix]), y[ix])
                    if train:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    losses.append(loss.detach())
            value = float(torch.stack(losses).sum()) / (
                max(len(si), len(idx)) if source else len(idx)
            )
            if train:
                sch.step(value)
            elif value < best and (not source or epoch > 20):
                best = value
                weights = copy.deepcopy(trainable.state_dict())
        if opt.param_groups[0]["lr"] <= 1.01e-7 and epoch > 20:
            break
    trainable.load_state_dict(weights)
    return epoch + 1


def source_model(arch, seed, parts, path):
    width = parts[0][0].shape[1]
    seed_all(seed)
    model = models.PretrainedPredictor(
        width,
        **arch,
        hidden_dims_predictor=[256, 128],
        drop_out_predictor=arch["drop_out"],
        output_dim=2,
    ).to(DEVICE)
    if not path.exists():
        sx, sy = parts[0]
        xx, yy = sampling.upsampling(sx.cpu().numpy(), sy.cpu().numpy())
        data = [(tensor(xx), tensor(yy).long()), parts[1]]
        dae = models.AEBase(width, **arch).to(DEVICE)
        steps = fit(dae, data, "dae")
        model.load_state_dict(dae.state_dict(), strict=False)
        del dae
        pred_steps = fit(model, data, "predict")
        print(path.stem, steps, pred_steps, flush=True)
        tmp = path.with_suffix(".part.pt")
        torch.save(model.state_dict(), tmp)
        tmp.replace(path)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.requires_grad_(False)


def run(task):
    acc = task.split("_")[0]
    doc = acc == "GSE140440"
    d = arrays(task)
    tr, va, ad, ev = (d[k] for k in ("tr", "va", "ad", "ev"))
    genes = d["sx"][tr].std(0) > 0
    bulk = MinMaxScaler().fit(d["sx"][tr][:, genes])
    parts = [
        (tensor(bulk.transform(d["sx"][i][:, genes])), tensor(d["sy"][i]).long()) for i in (tr, va)
    ]
    ix = hvgs(d["x"][ad])
    scaler = MinMaxScaler().fit(d["x"][ad][:, ix])
    xa, xe = [scaler.transform(d["x"][i][:, ix]) for i in [ad, ev]]
    tx = [
        (tensor(xa[i]), None)
        for i in train_test_split(np.arange(len(xa)), test_size=0.2, random_state=cfg.CELL_SEED)
    ]
    arch = dict(
        latent_dim=512 if doc else 32,
        h_dims=[256, 128] if doc else [512, 256],
        drop_out=0.1 if doc else 0.3,
    )
    for seed in cfg.SEEDS:
        if scorepath(task, "scDEAL", seed).exists():
            continue
        start = time.time()
        source = source_model(arch, seed, parts, OUT / f"{acc}_{seed}.pt")
        seed_all(seed)
        igraph.set_random_number_generator(random.Random(seed))
        ae = models.AEBase(len(ix), **dict(arch, h_dims=[512, 256])).to(DEVICE)
        pre = fit(ae, tx, "dae")
        net = models.DaNN(source, ae).to(DEVICE)
        aligned = fit(net, tx, "align", parts)
        net.eval()
        save(
            task,
            "scDEAL",
            seed,
            d["ids"][ev],
            predict(net, xe, DEVICE),
            predict(net, xa, DEVICE),
            source_genes=d["genes"][genes],
            target_genes=d["genes"][ix],
            epochs=[pre, aligned],
        )
        print(task, seed, len(ix), pre, aligned, round(time.time() - start, 1), flush=True)
        del net, ae, source


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        for task in cfg.TASKS:
            run(task)
