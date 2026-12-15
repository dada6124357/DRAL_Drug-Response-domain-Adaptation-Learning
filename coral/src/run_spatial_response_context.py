"""Apply the fixed spatial module to both expression cohorts. No tissue annotations are loaded."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from spatial_graph_refinement import local_data
from spatial_panel_io import ROOT, SEEDS, GSE_PREDICTION_ROOT, EMTAB_PREDICTION_ROOT, freeze, load_seed_scores, sections
from spatial_response_context import ResponseContext, panel_fractions, reference_tails

OUTPUT = ROOT / "results/spatial_response_context_final"


def run(output, oral_seeds=GSE_PREDICTION_ROOT, xenograft_seeds=EMTAB_PREDICTION_ROOT):
    with np.load(ROOT / "data/bulk_source/GDSC_CCLE_palbociclib_source.npz") as archive:
        genes = archive["genes"].astype(str)
    if len(genes) != 1000 or len(set(genes)) != len(genes):
        raise ValueError("The drug panel requires 1,000 distinct genes.")
    cohorts, profile_tables, predictions, input_receipts, fold_rows = {}, [], [], [], []
    for ds, section, ids, counts, coordinates, folder in sections(genes, oral_seeds, xenograft_seeds):
        probability = load_seed_scores(folder, ids, "score")
        expression, smoothed = local_data(counts, coordinates, probability)
        fractions = panel_fractions(expression)
        data = {"barcode": [i.split(":", 1)[1] for i in ids], 
                "fractions": fractions, "smoothed": smoothed, "profile": reference_tails(fractions, smoothed)}
        cohorts.setdefault(ds, {})[section] = data
        for seed in SEEDS:
            path = folder / f"seed_{seed}.npz"
            input_receipts.append({"dataset": ds, "section": section, "seed": seed,
                                   "path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix(),
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    for ds, cohort in cohorts.items():
        for held, data in cohort.items():
            peers = [name for name in cohort if name != held]
            if not peers:
                raise ValueError("At least one separate section is required for reference profiles.")
            context = ResponseContext.fit([cohort[name]["profile"] for name in peers])
            predictions.append(pd.DataFrame({
                "dataset": ds, "section": held, "barcode": data["barcode"],
                
                "spatial_context": context.predict(data["fractions"], data["smoothed"]),
            }))
            profile_tables.append(pd.DataFrame({"dataset": ds, "section": held, "gene": genes,
                                               "weight": context.gene_weights, "background": context.background}))
            fold_rows.append({"dataset": ds, "scored_section": held, "reference_sections": "|".join(peers),
                              "reference_midpoint": context.reference_midpoint})
    freeze(pd.concat(predictions, ignore_index=True), output)
    pd.concat(profile_tables, ignore_index=True).to_csv(output / "reference_gene_profiles.csv.gz", index=False)
    pd.DataFrame(fold_rows).to_csv(output / "fold_references.csv", index=False)
    pd.DataFrame(input_receipts).to_csv(output / "frozen_model_inputs.csv", index=False)
    protocol = {
        "drug": "palbociclib", "panel_size": 1000, "seeds": list(SEEDS),
        "model": "frozen DRAL + CORAL five-seed class-1 probabilities",
        "eligible_for_prediction": "all in-tissue spots, with no tissue-annotation restriction",
        "spatial_kernel": "four steps of a 0.5 self, 0.5 adjacent-spot random walk on a physical six-neighbor graph",
        "expression": "pool raw counts; normalize to 10,000 within the fixed panel; pseudocount 0.1 per gene; close to unit sum",
        "reference_profiles": "top and bottom quintiles of local drug score per separate reference section; section-equal influence",
        "weights": "per-gene median log(high/low) times the absolute mean sign across reference sections",
        "location": "average of the current section's unlabeled median axis value and the median midpoint of reference profiles",
        "fusion": "equal-weight average of the normal-CDF expression score and the spatially smoothed DRAL score",
        "threshold": 0.5,
        "scope": "Cohort transductive. Each section's frozen drug model was adapted on the other unlabeled sections. The spatial module uses only the other sections to estimate its reference profiles and uses the current section's unlabeled expression for normalization.",
        "selection": "development comparison on the two named cohorts; no pathology, occupancy or species-proportion variable in prediction",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--oral-seeds", type=Path, default=GSE_PREDICTION_ROOT)
    parser.add_argument("--xenograft-seeds", type=Path, default=EMTAB_PREDICTION_ROOT)
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        run(args.out, args.oral_seeds.resolve(), args.xenograft_seeds.resolve())


if __name__ == "__main__":
    main()
