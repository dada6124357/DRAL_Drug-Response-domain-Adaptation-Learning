"""SCAD weight_all with the published FX training example, no target responses."""

from common import cfg, np, arrays, DEVICE, torch, save, scorepath
from step07_train_scad import FX, MTLP, Discriminator, seed_everything
from sklearn.preprocessing import StandardScaler
from itertools import cycle, chain
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.nn.functional import binary_cross_entropy as bce
import time


def train(task):
    data = arrays(task)
    tr, ad, ev = data["tr"], data["ad"], data["ev"]
    source = data["sx"][tr]
    target = data["x"][ad]
    mask = (source.max(0) > 0) & (target.max(0) > 0)
    # Expression z matrices per domain, followed by SCAD's combined training scaler.
    xs = StandardScaler().fit_transform(source[:, mask])
    st = StandardScaler().fit(target[:, mask])
    xt = st.transform(target[:, mask])
    xe = st.transform(data["x"][ev][:, mask])
    scale = StandardScaler().fit(np.vstack([xs, xt]))
    src, tgt, query = [torch.as_tensor(scale.transform(x), device=DEVICE) for x in (xs, xt, xe)]
    y = data["sy"][tr]
    labels = torch.tensor(y[:, None], device=DEVICE, dtype=torch.float32)
    weight = 1 / np.bincount(y)[y]
    for seed in cfg.SEEDS:
        if scorepath(task, "SCAD", seed).exists():
            continue
        start = time.time()
        seed_everything(seed)
        sampler = WeightedRandomSampler(weight, len(y), replacement=True)
        batches = DataLoader(range(len(y)), batch_size=32, sampler=sampler)
        other = DataLoader(range(len(ad)), batch_size=32, shuffle=True)
        gen = FX(0.5, src.shape[1], 1024, 256).to(DEVICE)
        pred = MTLP(0.5, 1024, 256).to(DEVICE)
        disc = Discriminator(0.5, 1024, 256).to(DEVICE)
        opt = torch.optim.Adagrad(
            chain(gen.parameters(), pred.parameters(), disc.parameters()), lr=0.001
        )
        for epoch in range(20):
            for i, j in zip(cycle(batches), other):
                if min(len(i), len(j)) < 5:
                    continue
                a, b = gen(src[i]), gen(tgt[j])
                target_domain = torch.cat([torch.ones(len(i), 1), torch.zeros(len(j), 1)]).to(
                    DEVICE
                )
                loss = bce(pred(a), labels[i]) + 0.2 * bce(disc(torch.cat([a, b])), target_domain)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        gen.eval()
        pred.eval()
        with torch.no_grad():
            save(
                task,
                "SCAD",
                seed,
                data["ids"][ev],
                pred(gen(query)).cpu().numpy(),
                pred(gen(tgt)).cpu().numpy(),
                genes=data["genes"][mask],
            )
        print(task, seed, mask.sum(), round(time.time() - start, 1))


if __name__ == "__main__":
    for task in cfg.TASKS:
        train(task)
