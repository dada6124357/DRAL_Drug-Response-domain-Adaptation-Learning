"""Run scDEAL on the original target counts and fixed DRAL partitions."""

import gc
import gzip
import inspect
import os
import random
import sys
import tarfile

os.environ.setdefault("NUMBA_NUM_THREADS", "2")
import scanpy as sc
import igraph
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from common import CACHE, DEVICE, cfg, np, pd, save, scorepath, torch

sys.path.insert(0, str(cfg.PROJECT / "src/model_prototypes/scDEAL/scDEAL"))
import models
import sampling
import trainers
from DaNN.mmd import mmd_loss
from scanpypip import preprocessing

EPOCHS = 500
CHECKPOINTS = CACHE / "scdeal"
WORKFLOW = "scanpy500"


def primary_counts(accession, ids):
    folder = cfg.RAW / accession
    if accession == "GSE131984":
        with gzip.open(folder / "raw/GSE131984_scRNA_counts.txt.gz", "rt") as stream:
            barcodes = stream.readline().strip().split("\t")
            genes, rows = [], []
            for line in stream:
                symbol, values = line.rstrip("\r\n").split("\t", 1)
                genes.append(symbol)
                rows.append(sparse.csr_matrix(np.fromstring(values, sep="\t", dtype=np.int32)))
            counts = sparse.vstack(rows, format="csc").T
        keys = pd.read_csv(cfg.ANNOTATIONS / f"{accession}.csv").set_index("cell_id").loc[ids, "barcode"]
    else:
        import rdata
        obj = rdata.read_rda(folder / "GSE163836_IBC_sc10x_raw_counts.RData.gz")["rawCounts"]
        counts = sparse.csc_matrix((obj.x, obj.i, obj.p), shape=tuple(obj.Dim)).T
        genes, barcodes = obj.Dimnames
        keys = ids
    indices = pd.Index(barcodes).get_indexer(keys)
    if (indices < 0).any() or len(set(indices)) != len(ids):
        raise ValueError(f"Unmatched cells in {accession}")
    return counts[indices, :].toarray(), np.asarray(genes)


def raw_counts(task, ids):
    accession, _, line = task.partition("_")
    if not line:
        return primary_counts(accession, ids)
    with tarfile.open(cfg.RAW / accession / f"{accession}_RAW.tar") as archive:
        if accession == "GSE140440":
            members = {m.name.split("_")[0]: m for m in archive if m.isfile()}
            columns = []
            for cell in ids:
                with gzip.open(archive.extractfile(members[cell]), "rt") as stream:
                    table = pd.read_csv(stream, sep="\t", names=["symbol", "count"], keep_default_na=False)
                symbols = table.symbol.str.split("|", regex=False).str[-1]
                columns.append(table["count"].groupby(symbols).sum())
            frame = pd.concat(columns, axis=1).fillna(0)
            return frame.values.T, frame.index.to_numpy(str)

        first = 9017402 + 2 * cfg.LINES.index(line)
        selected = set(ids)
        panels = []
        for gsm, condition in [(first + 1, "PDS"), (first, "PDR")]:
            member = f"GSM{gsm}_{line}_{condition}.dge.txt.gz"
            with gzip.open(archive.extractfile(member), "rt") as stream:
                header = stream.readline().rstrip("\n").split("\t")
                use = [i for i, label in enumerate(header[1:], 1) if f"{condition}_{label}" in selected]
                table = pd.read_csv(stream, sep="\t", header=None, usecols=[0] + use,
                                    index_col=0, keep_default_na=False)
                table.columns = [f"{condition}_{header[i]}" for i in use]
                panels.append(table.groupby(level=0, sort=False).sum())
        frame = pd.concat(panels, axis=1).fillna(0)
        return frame.loc[:, ids].values.T, frame.index.to_numpy(str)


def prepare_cells(task):
    with np.load(CACHE / f"{task}.npz") as target:
        ids = target["ids"]
    counts, genes = raw_counts(task, ids)
    split = cfg.read(cfg.INPUTS / task / "split.json")
    ad = np.asarray(split["target_adaptation"])
    ev = np.asarray(split["target_evaluation"])
    assert set(ids[ad]).isdisjoint(ids[ev])
    data = sc.AnnData(np.asarray(counts[ad], dtype=np.float32))
    data.obs_names = ids[ad]
    data.var_names = pd.Index(genes.astype(str))
    data.var_names_make_unique()
    data.var["column"] = np.arange(counts.shape[1])
    sc.pp.filter_cells(data, min_genes=200)
    sc.pp.filter_genes(data, min_cells=3)
    data = preprocessing.cal_ncount_ngenes(data)
    data = preprocessing.receipe_my(
        data, l_n_genes=0, r_n_genes=20000, filter_mincells=3, filter_mingenes=200,
        percent_mito=100 if task.startswith("GSE140440") else 5, normalize=False, log=False,
    )
    # Apply the adaptation library-size target to every held-out cell before subsetting HVGs.
    median = np.median(data.X.sum(axis=1))
    sc.pp.normalize_total(data)
    sc.pp.log1p(data)
    sc.pp.highly_variable_genes(data, min_disp=0, max_disp=np.inf, max_mean=6)
    keep = data.var.highly_variable.to_numpy()
    query = np.asarray(counts[ev][:, data.var.column.to_numpy()], dtype=np.float32)
    total = query.sum(axis=1, keepdims=True)
    if total.min() <= 0:
        raise ValueError(f"Empty held-out cell in {task}")
    query = np.log1p(query[:, keep] / (total / median))
    train = data.X[:, keep]
    scaler = MinMaxScaler().fit(train)
    return dict(xa=scaler.transform(train), xe=scaler.transform(query), ids=ids[ev],
                adapt=data.obs_names.to_numpy(str), genes=data.var_names[keep].to_numpy(str))


class Batches(TensorDataset):
    def __getitems__(self, indices):
        return self[indices]


def batches(x, y):
    data = Batches(torch.as_tensor(x, dtype=torch.float32, device=DEVICE),
                   torch.as_tensor(y, dtype=torch.long, device=DEVICE))
    return DataLoader(data, batch_size=200, shuffle=True, collate_fn=lambda batch: batch)


def source_data(accession, oversample):
    with np.load(CACHE / f"{accession}_source.npz") as source:
        train, val = source["tr"], source["va"]
        expression = MinMaxScaler().fit_transform(source["x"])
        labels = source["y"]
        genes = source["genes"]
    x, y = expression[train], labels[train]
    if oversample:
        x, y = sampling.upsampling(x, y)
    return {"train": batches(x, y), "val": batches(expression[val], labels[val])}, genes


def settings(accession):
    if accession == "GSE140440":
        return dict(latent_dim=512, h_dims=[256, 128], drop_out=0.1)
    # HN137 recipe for tasks with no study-specific settings in scDEAL.
    return dict(latent_dim=32, h_dims=[512, 256], drop_out=0.3)


def predictor(width, arch):
    return models.PretrainedPredictor(
        width, **arch, hidden_dims_predictor=[256, 128],
        drop_out_predictor=arch["drop_out"], output_dim=2, freezed=False,
    ).to(DEVICE)


def optimizer(net):
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    return opt, torch.optim.lr_scheduler.ReduceLROnPlateau(opt)


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    igraph.set_random_number_generator(random.Random(seed))
    trainers.mask_rng.manual_seed(seed)


class MemoryCheckpoint:
    """The pinned trainers restore their best state and also save redundant copies."""
    def __getattr__(self, name):
        return getattr(torch, name)

    def save(self, state, path):
        if path != "memory":
            raise ValueError(f"Unexpected checkpoint path {path}")


def configure_trainers():
    trainers.print = lambda *args: None
    trainers.torch = MemoryCheckpoint()
    trainers.mask_rng = torch.Generator(device=DEVICE)
    # Change only the Bernoulli generator in the pinned trainer. Keep its in-place
    # masking and a separate RNG stream so dropout and shuffling are unaffected.
    source = inspect.getsource(trainers.train_DAE_model)
    old = ("y = np.random.binomial(1, 0.2, (z.shape[0], z.shape[1]))\n"
           "                z[np.array(y, dtype= bool),] = 0")
    if source.count(old) != 1:
        raise RuntimeError("Restore the pinned scDEAL trainers.py with Step 00.")
    mask = "z.masked_fill_(torch.rand(z.shape, device=z.device, generator=mask_rng) < 0.2, 0)"
    exec(source.replace(old, mask), vars(trainers))


def train(net, loaders, dae):
    opt, scheduler = optimizer(net)
    runner = trainers.train_DAE_model if dae else trainers.train_predictor_model
    loss = torch.nn.MSELoss() if dae else torch.nn.CrossEntropyLoss()
    model, history = runner(net, loaders, opt, loss, EPOCHS, scheduler, save_path="memory")
    assert len(history) == 2 * EPOCHS and np.isfinite(list(history.values())).all()
    return model


def checkpoint(accession, seed):
    return CHECKPOINTS / f"bulk_{accession}_{seed}.pt"


def fit_bulk(accession, seed, loaders, width):
    seed_all(seed)
    arch = settings(accession)
    dae = train(models.AEBase(width, **arch).to(DEVICE), loaders, True)
    net = predictor(width, arch)
    missing, extra = net.load_state_dict(dae.state_dict(), strict=False)
    assert all(key.startswith("predictor.") for key in missing)
    assert all(key.startswith(("decoder", "final_layer")) for key in extra)
    del dae
    net = train(net, loaders, False)
    path = checkpoint(accession, seed)
    tmp = path.with_suffix(".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)


def fit_cells(task, seed, bulk, genes, cells):
    seed_all(seed)
    accession = task.split("_")[0]
    arch = settings(accession)
    xa = cells["xa"]
    split = train_test_split(np.arange(len(xa)), test_size=0.2, random_state=42)
    target = {phase: batches(xa[ix], np.zeros(len(ix))) for phase, ix in zip(("train", "val"), split)}
    encoder = models.AEBase(xa.shape[1], **arch).to(DEVICE)
    source = predictor(len(genes), arch)
    source.load_state_dict(torch.load(checkpoint(accession, seed), weights_only=True, map_location=DEVICE))
    train(encoder, target, True)
    opt, scheduler = optimizer(encoder)
    model = models.DaNN(source_model=source, target_model=encoder, fix_source=False).to(DEVICE)
    net, history, _, _ = trainers.train_DaNN_model2(
        model, bulk, target, opt, torch.nn.CrossEntropyLoss(), EPOCHS, scheduler,
        dist_loss=lambda x, y: mmd_loss(x, y, 1000), weight=0.25,
        best_model_cache="memory", save_path="memory", device=DEVICE.type,
    )
    assert len(history) == 2 * EPOCHS and np.isfinite(list(history.values())).all()
    net.eval()

    @torch.no_grad()
    def predict(x):
        rep = net.target_model.encode(torch.as_tensor(x, device=DEVICE, dtype=torch.float32))
        return net.source_model.predictor(rep)[:, 1].cpu().numpy().astype(float)

    save(task, "scDEAL", seed, cells["ids"], predict(cells["xe"]), predict(xa),
         source_genes=genes, target_genes=cells["genes"], epochs=[EPOCHS, EPOCHS],
         validation=np.asarray([history[i, "val"] for i in range(EPOCHS)]),
         adapt_ids=cells["adapt"], workflow=WORKFLOW)


def complete(task, seed):
    path = scorepath(task, "scDEAL", seed)
    if not path.exists():
        return False
    with np.load(path) as saved:
        return "workflow" in saved and saved["workflow"].item() == WORKFLOW


def main():
    CHECKPOINTS.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    configure_trainers()
    for accession in cfg.DRUGS:
        tasks = [task for task in cfg.TASKS if task.startswith(accession)]
        tasks = [task for task in tasks if not all(complete(task, seed) for seed in cfg.SEEDS)]
        if not tasks:
            continue
        missing = [seed for seed in cfg.SEEDS if not checkpoint(accession, seed).exists()]
        if missing:
            loaders, genes = source_data(accession, oversample=True)
            for seed in missing:
                fit_bulk(accession, seed, loaders, len(genes))
                print("Bulk", accession, seed, flush=True)
            del loaders
        bulk, genes = source_data(accession, oversample=False)
        for task in tasks:
            cells = prepare_cells(task)
            for seed in cfg.SEEDS:
                if not complete(task, seed):
                    fit_cells(task, seed, bulk, genes, cells)
                    print(task, seed, flush=True)
                    gc.collect()
        del bulk
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
