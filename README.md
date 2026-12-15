# DRAL

DRAL (Drug Response Domain Adaptation Learning) transfers a drug response model trained on bulk cell lines to single-cell and spatial transcriptomes. This repository contains the source code, model configuration, and links to the original datasets.

## Method

1. **Prepare the inputs.** For the primary paclitaxel and palbociclib tasks, select 1,000 genes by absolute Spearman correlation with continuous response in GDSC training lines. Match and deduplicate CCLE lines by cell-line identity and map CCLE responses using lines shared with GDSC training. Use the same ordered gene panel in the source and target matrices.
2. **Transform expression and fit DRAL.** Fit the low-rank hurdle rank transform separately on each source platform's training rows and on the unlabeled target adaptation partition. Pretrain the variational autoencoder, train the source response head, and adapt using the source classification and ranking losses, variational reconstruction, corruption consistency and CORAL covariance alignment. Select the adaptation checkpoint by source validation AUROC.
3. **Score single cells.** Refine each seed's prediction by expression-neighbor consensus. Standardize evaluation scores using that seed's unlabeled adaptation scores and average the standardized scores across seeds for the single-cell ensemble.
4. **Score spatial spots.** Normalize within-panel spot counts and adapt on the other sections of the cohort. The spatial context module smooths scores on a coordinate graph and combines them with expression contrasts derived from high and low scoring spots in the other sections. Tissue annotations are read by the separate evaluation script.

The numerical settings and seeds are specified in [dral_transfer.json](coral/configs/dral_transfer.json).

## Code and inputs

| Task | Entry point |
| --- | --- |
| Single-cell transfer and GSE208253 spot scoring | [run_dral_transfer.py](coral/src/run_dral_transfer.py) |
| E-MTAB-11720 spot scoring | [run_coral_emtab11720.py](coral/src/run_coral_emtab11720.py) |
| Spatial context scores | [run_spatial_response_context.py](coral/src/run_spatial_response_context.py) |
| Spatial evaluation with tissue annotations | [evaluate_frozen_spatial_context.py](coral/src/evaluate_frozen_spatial_context.py) |

Install the dependencies and view the command-line options from the repository root.

```console
python -m pip install -r requirements.txt
python coral/src/run_dral_transfer.py --help
python coral/src/run_spatial_response_context.py --help
```

Training requires locally prepared expression matrices and split definitions. The [experiment configuration](coral/configs/transfer_experiment.json) gives the expected input paths relative to `coral/`. See [data sources and input formats](docs/DATA_SOURCES.md) for the download records and matrix fields.

DRAL code, configuration, and documentation are distributed under the [MIT License](LICENSE). The source datasets carry the terms specified at their respective deposits.
