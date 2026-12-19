"""Fit scDEAL with a common source model per study and seed."""
import argparse
import contextlib
import io
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import time
from concurrent.futures import ProcessPoolExecutor

from config import CELL_SEED, SEEDS, TASKS
from benchmark import PROTOS, SCORES, inputs, save_scores
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(PROTOS / "scDEAL/scDEAL"))
import models, sampling, trainers
from DaNN.mmd import mmd_loss

BATCH_SIZE = 200
EPOCHS = 200
LR = 0.01
ARCH = {"latent_dim": 32, "h_dims": [512, 256], "drop_out": 0.3}
PREDICTOR = [256, 128]
MMD_WEIGHT = 0.25
MMD_SIGMA = 1000


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(x_tr, x_va, y_tr, y_va, device):
    out = {}
    for name, x, y in (("train", x_tr, y_tr), ("val", x_va, y_va)):
        xt = torch.as_tensor(x, device=device, dtype=torch.float32)
        yt = xt if y is None else torch.as_tensor(y, device=device, dtype=torch.long)
        out[name] = DataLoader(TensorDataset(xt, yt), batch_size=BATCH_SIZE, shuffle=True)
    return out


def opt_sched(model, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    return opt, torch.optim.lr_scheduler.ReduceLROnPlateau(opt)


@torch.inference_mode()
def predict(aligned, x, device):
    # The upstream prediction head already applies a sigmoid.
    features = aligned.target_model.encode(torch.as_tensor(x, device=device, dtype=torch.float32))
    return aligned.source_model.predict(features)[:, 1].cpu().numpy().astype(np.float64)


def run_seed(job):
    seed, selected = job
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    started = time.perf_counter()
    completed = set()
    with TemporaryDirectory(dir=SCORES, prefix=f"scdeal_{seed}_") as workspace:
        for cl in selected:
            d = inputs(cl)
            train, val = d["tr"], d["va"]
            labels = d["sy"]
            src_log = np.log1p(np.maximum(d["sx"], 0.0))
            sx = MinMaxScaler(clip=True).fit(src_log[train]).transform(src_log).astype(np.float32)
            acc = cl.split("_")[0]
            checkpoint = Path(workspace) / acc
            checkpoint.mkdir(exist_ok=True)
            if acc not in completed:
                with contextlib.redirect_stdout(io.StringIO()):
                    seed_all(seed)
                    x_up, y_up = sampling.upsampling(sx[train], labels[train])
                    bulk_dae = models.AEBase(sx.shape[1], **ARCH).to(device)
                    opt, sch = opt_sched(bulk_dae, LR)
                    dae_pt = str(checkpoint / f"bulk_dae_{seed}.pt")
                    trainers.train_DAE_model(
                        bulk_dae, make_loaders(x_up, sx[val], None, None, device),
                        opt, nn.MSELoss(), EPOCHS, sch, save_path=dae_pt,
                    )
                    bulk_pred = models.PretrainedPredictor(
                        sx.shape[1], **ARCH, pretrained_weights=dae_pt,
                        hidden_dims_predictor=PREDICTOR, drop_out_predictor=ARCH["drop_out"], output_dim=2,
                    ).to(device)
                    opt, sch = opt_sched(bulk_pred, LR)
                    pred_pt = str(checkpoint / f"bulk_pred_{seed}.pt")
                    trainers.train_predictor_model(
                        bulk_pred, make_loaders(x_up, sx[val], y_up, labels[val], device),
                        opt, nn.CrossEntropyLoss(), EPOCHS, sch, save_path=pred_pt,
                    )

                completed.add(acc)
                print(acc, "scDEAL source", seed, round(time.perf_counter()-started, 1), flush=True)
            adapt, test = d["ad"], d["ev"]
            x_raw = d["x"]
            tx_log = np.maximum(x_raw, 0.0).astype(np.float32)
            scaler = MinMaxScaler(clip=True).fit(tx_log[adapt])
            xa = scaler.transform(tx_log[adapt]).astype(np.float32)
            xe = scaler.transform(tx_log[test]).astype(np.float32)

            km = KMeans(n_clusters=4, random_state=CELL_SEED, n_init=10).fit(xa)
            clusters = km.labels_.astype(np.int64)
            a_tr, a_va = train_test_split(np.arange(len(xa)), test_size=0.2, random_state=CELL_SEED)

            with contextlib.redirect_stdout(io.StringIO()):
                seed_all(seed)
                dae_pt = str(checkpoint / f"bulk_dae_{seed}.pt")
                pred_pt = str(checkpoint / f"bulk_pred_{seed}.pt")
                bulk_pred = models.PretrainedPredictor(
                    sx.shape[1], **ARCH, pretrained_weights=dae_pt,
                    hidden_dims_predictor=PREDICTOR, drop_out_predictor=ARCH["drop_out"], output_dim=2,
                ).to(device)
                bulk_pred.load_state_dict(torch.load(pred_pt, map_location=device, weights_only=False))

                target_dae = models.AEBase(xa.shape[1], **ARCH).to(device)
                opt, sch = opt_sched(target_dae, LR)
                t_loaders = make_loaders(xa[a_tr], xa[a_va], clusters[a_tr], clusters[a_va], device)
                t_dae_pt = str(checkpoint / f"tdae_{cl}_{seed}.pt")
                trainers.train_DAE_model(
                    target_dae, t_loaders, opt, nn.MSELoss(), EPOCHS, sch, save_path=t_dae_pt,
                )

                aligned = models.DaNN(source_model=bulk_pred, target_model=target_dae, fix_source=False).to(device)
                opt, sch = opt_sched(target_dae, LR)
                al_pt = str(checkpoint / f"al_{cl}_{seed}.pt")
                aligned, _, _, _ = trainers.train_DaNN_model2(
                    aligned, make_loaders(sx[train], sx[val], labels[train], labels[val], device),
                    t_loaders, opt, nn.CrossEntropyLoss(), EPOCHS, sch,
                    dist_loss=lambda a, b: mmd_loss(a, b, MMD_SIGMA), weight=MMD_WEIGHT,
                    save_path=al_pt, best_model_cache="memory", device=device.type,
                )
                aligned.eval()
                adapt_scores = predict(aligned, xa, device)
                eval_scores = predict(aligned, xe, device)

            save_scores(cl, "scDEAL", seed, d["ids"][test], eval_scores, adapt_scores)
            print(cl, "scDEAL", seed, round(time.perf_counter()-started, 1), flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--seed", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    SCORES.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, args.task) for seed in dict.fromkeys(args.seed)]
    workers = min(len(jobs), max(1, args.workers))
    if workers == 1:
        for job in jobs:
            run_seed(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run_seed, jobs))


if __name__ == "__main__":
    main()
