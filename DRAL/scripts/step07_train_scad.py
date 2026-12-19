"""Train SCAD and select checkpoints by source validation AUROC."""
import copy
import random
import sys

from benchmark import PROTOS, inputs, save_scores, tasks
from config import SEEDS
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(PROTOS / "SCAD/SCAD/model"))
from SCADmodules import FX, MTLP, Discriminator


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_scad(src_x, src_y, src_train, src_val, tgt_adapt, tgt_eval, device):
    # Estimate scaling parameters from source training and unlabeled adaptation profiles.
    scaler = StandardScaler().fit(np.vstack([src_x[src_train], tgt_adapt]))
    sx_tr = scaler.transform(src_x[src_train]).astype(np.float32)
    sx_va = scaler.transform(src_x[src_val]).astype(np.float32)
    ta = scaler.transform(tgt_adapt).astype(np.float32)
    te = scaler.transform(tgt_eval).astype(np.float32)

    sx_tr_t = torch.as_tensor(sx_tr, device=device, dtype=torch.float32)
    sy_tr_t = torch.as_tensor(src_y[src_train], device=device, dtype=torch.float32).unsqueeze(1)
    sx_va_t = torch.as_tensor(sx_va, device=device, dtype=torch.float32)
    ta_t = torch.as_tensor(ta, device=device, dtype=torch.float32)
    te_t = torch.as_tensor(te, device=device, dtype=torch.float32)

    y_tr_np = src_y[src_train]
    counts = np.bincount(y_tr_np, minlength=2).astype(np.float64)
    p_sample = np.where(y_tr_np == 1, 1.0 / max(counts[1], 1.0), 1.0 / max(counts[0], 1.0))
    p_sample /= p_sample.sum()

    h_dim, z_dim, dropout, lam1, mb = 512, 128, 0.5, 1.0, 64
    bce = nn.BCELoss()
    for seed in SEEDS:
        seed_everything(seed)
        gen = FX(dropout, sx_tr.shape[1], h_dim, z_dim).to(device)
        predictor = MTLP(dropout, h_dim, z_dim).to(device)
        disc = Discriminator(dropout, h_dim, z_dim).to(device)
        params = list(gen.parameters()) + list(predictor.parameters()) + list(disc.parameters())
        opt = torch.optim.Adam(params, lr=1e-3)
        best_auc, best_gen, best_pred = -np.inf, None, None
        for step in range(250):
            gen.train()
            predictor.train()
            disc.train()
            s_idx = np.random.choice(len(sx_tr), size=mb, replace=True, p=p_sample)
            t_idx = np.random.choice(len(ta), size=mb, replace=len(ta) < mb)
            fs, ft = gen(sx_tr_t[s_idx]), gen(ta_t[t_idx])
            cls_loss = bce(predictor(fs), sy_tr_t[s_idx])
            dom_s, dom_t = disc(fs), disc(ft)
            loss = cls_loss + lam1 * (bce(dom_s, torch.ones_like(dom_s)) + bce(dom_t, torch.zeros_like(dom_t)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            if (step + 1) % 10 == 0:
                gen.eval()
                predictor.eval()
                with torch.no_grad():
                    vp = predictor(gen(sx_va_t)).squeeze(1).cpu().numpy()
                auc = float(roc_auc_score(src_y[src_val], vp))
                if auc > best_auc:
                    best_auc = auc
                    best_gen, best_pred = copy.deepcopy(gen.state_dict()), copy.deepcopy(predictor.state_dict())
        gen.load_state_dict(best_gen)
        predictor.load_state_dict(best_pred)
        gen.eval()
        predictor.eval()
        with torch.no_grad():
            ap = predictor(gen(ta_t)).squeeze(1).cpu().numpy()
            ep = predictor(gen(te_t)).squeeze(1).cpu().numpy()
        yield seed, ep, ap


if __name__ == "__main__":
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for task in tasks():
        data = inputs(task)
        runs = run_scad(data["sx"], data["sy"], data["tr"], data["va"],
                        data["x"][data["ad"]], data["x"][data["ev"]], device)
        for seed, eval_scores, adapt_scores in runs:
            save_scores(task, "SCAD", seed, data["ids"][data["ev"]], eval_scores, adapt_scores)
        print(task, "SCAD", len(SEEDS), "seeds", flush=True)
