# DRAL method comparisons and spatial controls

This workflow reproduces the five-method benchmark, component analyses, sensitivity checks and spatial controls in Figure 2 and Tables S5–S6 and S12–S15.

Run the commands below from the repository root after completing the [core workflow](../../../README.md) through Step 05 and Steps 13–16. Include the comparator downloads in Step 00. The shared-panel results for Table S15A are provided in the reference files. For a new configuration, start with a fresh copy because completed seed files are reused.

## Run the analyses

```text
cd DRAL/experiments/review
python step00_fetch_csgda.py
python step01_inputs.py
python step02_ablate.py
python step03_scad.py
python step04_csa.py
python graph_check.py
python step05_sparx_graphs.py
python sparx_spatial.py
python step06_scdeal.py
python step07_diagnostics.py
python step07_spatial_control.py
python step08_csgda.py
python step09_sparx.py
python step10_evaluate.py
python step11_plot_fig2.py
```

The remaining steps and output paths in this guide are relative to `DRAL/experiments/review`.

## Outputs

- `figures/Fig2` in PDF, editable SVG and PNG. The top panels compare five methods. Panel A averages DU145 and PC3 within GSE140440. In panel C, the two GSE140440 columns show DU145 and PC3, in that order. Panels B and D show the seven GSE298567 models. Changes in the lower panels equal modified AUROC minus full AUROC.
- `tables/benchmark.csv`, `group_metrics.csv`, `by_study.csv` and `seed_metrics.csv` contain the ensemble results, macro means and individual fits. Table S6 reports the mean and sample standard deviation of AUROC and F1 across five fits per model and method. The two summary rows use the group means in `single_run_means.csv`, weighting studies or breast cancer models equally. Table S12C uses `seed_metrics.csv` for the mean AUROC per model and variant. The no-diffusion analysis reuses the five fitted models for each task.
- `tables/scaling_diagnostic.csv` holds the MCF7 and BT474 graph swaps. The Before column uses the original classifier probabilities. LHRT and MinMax identify the graphs applied to the same probabilities. Seed 0 denotes the ensemble.
- `tables/seed_diagnostics.csv` uses seed 0 to identify the ensemble. Table S13A uses the five four-run subsets in `loo.csv`. Tables S13B and S13C report individual runs and graph swaps from `seed_diagnostics.csv` and `scaling_diagnostic.csv`, respectively. Higher scores always indicate the source-sensitive class.
- `tables/spatial_summary.csv` reports mean AUROCs across subjects at each stage and the number of subjects with a final AUROC above 0.5 (Table S14A). `random_spatial_means.csv` contains the 200 random-score replicates. `sparx_subjects.csv` records separate within-section SpaRx estimates.
- `tables/alternative_settings.csv` contains the shared-panel results for scDEAL, SCAD and SpaRx used in Table S15A. `graph_check.csv` records the selected graphs for bulk training, bulk validation, target adaptation and target evaluation. Edge counts exclude self-loops and count both directions.
- `reference_tables` contains the submitted numerical summaries and ensemble predictions. Recalculated values go to `tables`. The reference check draws the revised Fig. 2 separately from any newly trained results.
- For Table S15D, `check_revision.py` reads `bulk_ensemble.csv.gz` (mean sensitive-class scores from five fits per test line), calculates AUROC by task and averages the task AUROCs within each study. It checks these results against `bulk_auroc.csv`. The two scDEAL columns use its pretrained bulk predictor with scaling fitted on all bulk lines or training lines only. The check starts from the saved scores.

## Protocol

All methods use the same response convention, training lines, held-out cell IDs and seeds 11, 22, 33, 44 and 55. Source response harmonization and the bulk–target gene identifier universe are shared. Feature selection, scaling and graph construction differ by method. Graph methods may use other evaluation profiles during inference. Only evaluation scripts read held-out target responses. For the two small prostate tasks, the number of components and Seurat neighbor counts are bounded by the available cells.

The SCAD, scDEAL and SpaRx modules are obtained through the release manifest. Table S5 reports ensemble performance. Table S15 compares preprocessing workflows and lists input dimensions. Step 06 uses the pinned scDEAL Scanpy preprocessing and trainers. It scales the full bulk expression matrix and fits a separate scaler to highly variable genes in quality-filtered adaptation cells. It keeps every evaluation cell. Each stage runs for 500 epochs with validation-based weight selection, using GSE140440 settings for docetaxel and HN137 settings for the other tasks. The denoising mask uses a separate PyTorch random stream. To update an existing benchmark, install the benchmark requirements, repeat the repository Step 00 to fetch scDEAL preprocessing, then run comparison Steps 06, 10 and 11. The scDEAL and SCAD runs share source labels with DRAL. SpaRx uses the simulation graph for dissociated cells and coordinate neighbors for tissue. For spatial SpaRx the target is one complete unlabeled section. DRAL uses other individuals as the reference. Tissue identity is the spatial outcome.

[CSGDA](https://github.com/yanfen-git/CSGDA-code/tree/fbf1ebef4eb89af2161cb3dbabdd5811dbc41454) supplies GT_drug.py, GTLayer.py, overlapLoss.py and the CancerSEA gene sets. Step 00 verifies their SHA-256 checksums. We reconstructed the bulk-to-single-cell workflow in [Yan et al., Section 3.2 and Appendix G](https://doi.org/10.1093/bioinformatics/btag726) on the DRAL partitions. The release provides the encoder blocks, overlap penalty and marker sets. The following steps implement the published graph and attention equations.

- Step 04 converts log-normalized single-cell counts to log1p counts per 100,000. The bulk data use log2(TPM + 1). It standardizes both domains separately, using only training or adaptation profiles to estimate scaling. The eight CancerSEA means define cell states and the symmetric binary cosine graph (15 neighbors). Each graph undergoes two structure updates per GCN update over 300 epochs. The squared fidelity term has unit weight in this reconstruction. The graph checkpoint maximizes accuracy on 20% of inferred states, with the first maximum retained. Graph initialization and splitting use seed 42. The graph checker validates the saved matrices.
- Step 08 projects the full shared feature matrix and masks nonedges before the attention softmax (Eq. 12). It trains for 100 epochs with the schedules in Appendix G.4 and selects the first maximum AUROC on the separate bulk validation graph. Each task has five predictions under scores/CSGDA. The task-level evaluation uses held-out target cells.
- Step 10 checks the model selection and score normalization for each CSGDA run. Step 11 redraws the panels from the ensemble metrics.

Optional arguments for step02_ablate.py are one or more of DRAL, NoRank, NoLHRT and Pooled. The default runs all four. Steps 04 and 08 accept one or more task identifiers from config.TASKS and otherwise process every task. See the Methods and Tables S5–S6 and S12–S15 for the analysis definitions.
