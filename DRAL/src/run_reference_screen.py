"""Fit and score six drugs in both complete, unlabeled single-cell references."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

from domain_lhrt import LowRankHurdleRankTransform
from dral_transfer_model import TransferSettings, fit_transfer, prediction_logits
from run_dral_transfer import HERE, read_json, source_data
from spatial_consensus import NeighborhoodConsensus

INPUT = HERE / "data/reference_screen"
DRUGS = ("Palbociclib", "Paclitaxel", "Cisplatin", "5-Fluorouracil", "Docetaxel", "Cetuximab")
JOINT = {"Palbociclib": "GSE131984", "Paclitaxel": "GSE163836"}


def source_for(drug):
    if drug in JOINT:
        task = read_json(HERE / "configs/transfer_experiment.json")["single_cell"][JOINT[drug]]
        values, labels, _, genes, train, val, _ = source_data(HERE / task["source"], read_json(HERE / task["split"]))
    else:
        with np.load(INPUT / f"GDSC_{drug}.npz", allow_pickle=False) as data:
            raw, labels, genes, train, val = (data[key] for key in ("source", "source_y", "genes", "train", "val"))
        values = LowRankHurdleRankTransform().fit(raw[train]).transform(raw)
    return values, labels, genes, train, val


def run(output, device):
    config = read_json(HERE / "configs/dral_transfer.json")
    donors = pd.read_csv(INPUT / "donors.csv").set_index(["tissue","cell_id"], verify_integrity=True)
    rows, receipt = [], []
    for drug in DRUGS:
        values, labels, genes, train, val = source_for(drug)
        for tissue in ("MB","OSCC"):
            with np.load(INPUT / f"{tissue}__{drug}.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["genes"], genes)
                raw, ids, split = (data[key] for key in ("expression","ids","adaptation"))
            target = LowRankHurdleRankTransform().fit(raw[split]).transform(raw)
            adapt = target[split]
            graph = NeighborhoodConsensus(**config["spatial_consensus"]).fit(adapt)
            scores = pd.DataFrame({"tissue":tissue, "drug":drug, "cell_id":ids,
                                   "donor":donors.loc[tissue].loc[ids, "donor"].to_numpy()})
            columns = []
            for seed in config["seeds"]:
                model, history = fit_transfer(values, labels, train, val, adapt, seed,
                                              TransferSettings(**config["training"]), device)
                probability = expit(prediction_logits(model, torch.as_tensor(target, device=device)))
                column = f"seed_{seed}"
                scores[column] = graph.query(target, probability, graph.smooth_reference(probability[split]))
                columns.append(column)
                receipt.append({"tissue":tissue,"drug":drug,"seed":seed,"source_train":len(train),
                                "source_validation":len(val),"reference_adaptation":len(split),
                                "reference_scored":len(ids),"source_validation_auroc":max(x["source_validation_auroc"] for x in history)})
                print(f"{drug} {tissue} {column}", flush=True)
            scores["score"] = scores[columns].mean(axis=1)
            rows.append(scores)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(output / "reference_cells.csv.gz", index=False,
                                                compression={"method":"gzip", "mtime":0})
    pd.DataFrame(receipt).to_csv(output / "training_receipt.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE.parent / "save/reference_screen")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    with threadpool_limits(limits=3):
        run(args.out, torch.device(args.device))

