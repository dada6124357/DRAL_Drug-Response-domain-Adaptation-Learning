# DRAL

Drug Response Domain Adaptation Learning (DRAL) transfers drug response signatures from bulk cell lines to single cells and spatial transcriptomes. This repository accompanies **DRAL transfers drug response signatures from bulk cell lines to single cells and spatial transcriptomes**.

[Run from source data](#run-from-source-data) · [Check the published results](#check-the-published-results) · [Data sources and versions](docs/DATA_SOURCES.md)

## Run from source data

Download the code and open a terminal in the directory containing this README. Run the commands below in order. We used Python 3.13.3 on Windows with PyTorch 2.6.0 and CUDA 12.4. The scripts use CUDA when available and fall back to the CPU. Start with a fresh Python environment.

### 00 · Install dependencies and prepare inputs

```bash
python -m pip install -r requirements-benchmarks.txt
python DRAL/scripts/step00_prepare_inputs.py
```

Step 00 extracts 30 inputs from the three [data-v1 archives](https://github.com/dada6124357/DRAL_Drug-Response-domain-Adaptation-Learning/releases/tag/data-v1) and downloads the two CCLE files directly from the Broad Institute. It also fetches seven Python modules at the exact scDEAL, SCAD and SpaRx revisions used here. The total download is about 2.06 GB. Allow about 4.2 GB for the archives and extracted inputs, plus room for the environment and generated results.

Step 00 checks file sizes and SHA-256 digests against [inputs.csv](docs/inputs.csv). It reuses verified files and cached archives. When it finishes, the terminal should show `Verified 39 files against docs/inputs.csv.` Run `python DRAL/scripts/step00_prepare_inputs.py --check` at any time to check the installation offline. For manual setup, see [Data sources](docs/DATA_SOURCES.md).

For DRAL alone, add `--skip-models` to Step 00. This prepares all 32 study inputs, including CCLE. Run Step 00 again without that option before comparing methods in Steps 06–10.

### 01–03 · Build the source panels and split the cells

```bash
python DRAL/scripts/step01_extract_gdsc_assays.py
python DRAL/scripts/step02_build_bulk_panel.py
python DRAL/scripts/step03_prepare_single_cells.py
```

Step 01 reads the fitted GDSC assays. Step 02 matches cell lines, separates training, validation and test lines, and calibrates drug responses against GDSC2. It ranks genes by their association with response after adjustment for cancer type. For single cells, a gene must reach 1 TPM in at least 10% of training lines on each contributing expression platform. Step 03 aligns the counts to the 3,000 selected genes and writes the adaptation and evaluation partitions.

**Check**  `DRAL/results/inputs/` should contain 11 tasks from four studies. Together they have 3,402 evaluation cells.

### 04–05 · Train and evaluate DRAL

```bash
python DRAL/scripts/step04_train_dral.py
python DRAL/scripts/step05_evaluate_dral.py
```

Step 04 fits the expression transform (LHRT) on training or adaptation profiles, trains the transfer model with CORAL, and selects each checkpoint by bulk validation AUROC. Evaluation cells query the expression neighborhood learned from adaptation cells. Step 05 writes per-task results and the mean held-out bulk AUROC to `DRAL/results/`.

For a first run, try `python DRAL/scripts/step04_train_dral.py --task GSE131984`. Run the full Step 04 before Step 05. The model settings and five seeds are in [config.py](DRAL/scripts/config.py).

### 06–10 · Compare four methods and draw Figure 2

```bash
python DRAL/scripts/step06_train_scdeal.py
python DRAL/scripts/step07_train_scad.py
python DRAL/scripts/step08_train_sparx.py
python DRAL/scripts/step09_compare_models.py
python DRAL/scripts/step10_plot_fig2.py
```

The four methods use the same partitions and bootstrap samples. For each fit, Step 09 standardizes scores against its adaptation population. It averages the five standardized scores and classifies cells at a threshold of zero.

**Check**  `DRAL/results/benchmark/task_metrics.csv` has 44 rows. `summary.csv` contains study means and `table_s7.csv` contains means and sample standard deviations across fits. Step 10 writes the AUROC and F1 panels to `DRAL/figures/`.

### 11–12 · Test Hallmark enrichment and draw Figure 3A

```bash
python DRAL/scripts/step11_hallmark_enrichment.py
python DRAL/scripts/step12_plot_fig3a.py
```

Step 11 uses Step 05 scores to rank genes in SUM159, FC-IBC-02 and DU145. It tests both tails against the Hallmark collection. Step 12 plots the leading significant terms from `DRAL/results/biology/hallmark_ora_all.csv`.

### 13–15 · Prepare spatial inputs and hold out one subject at a time

```bash
python DRAL/scripts/step13_build_spatial_bulk.py
python DRAL/scripts/step14_prepare_spatial_sections.py
python DRAL/scripts/step15_train_spatial_dral.py
```

Step 13 applies the Step 02 ranking with a stricter filter. Spatial panels require at least 1 TPM in 90% of training lines on each contributing platform and matching feature annotations. Step 14 aligns counts, barcodes and coordinates across 16 sections.

Step 15 fits a separate model for each drug, seed and held-out subject. The reference consists of the other three mice in E-MTAB-11720 or the other nine patients in GSE208253. Both sections of P7 (S7 and S8) and both sections of P8 (S9 and S10) stay together in their respective folds. The [patient map](DRAL/resources/spatial/GSE208253_patients.csv) defines the assignments.

For a partial run, append `--dataset GSE208253 --drug Palbociclib` to Step 15. Rerunning the full command reuses complete folds with matching input checksums. Use `--force` to refit. Step 16 expects all three drugs in both cohorts.

### 16–19 · Evaluate tissue localization and draw Figures 3–5

```bash
python DRAL/scripts/step16_evaluate_spatial.py
python DRAL/scripts/step17_spatial_biology.py
python DRAL/scripts/step18_plot_fig3.py
python DRAL/scripts/step19_plot_fig4_fig5.py
python DRAL/scripts/plot_supplementary.py
```

Step 16 joins tissue annotations to the predictions. It calculates section AUROCs and averages repeated sections within each patient before estimating cohort means and bootstrap intervals. Step 17 estimates program trends within mice and paired regional differences within patients. Step 18 combines the Step 11 and Step 17 results. Step 19 and the supplementary script use the original H&E images.

**Check**  Look in `DRAL/results/spatial/` for 80 section-level AUROCs and in `DRAL/results/biology/` for the two paired tests. The plots appear in `DRAL/figures/` when you run the plotting steps.

## Check the published results

The [reference tables](DRAL/reference) contain ensemble predictions and summary statistics. To recompute the main metrics and draw Figures 2 and 3 directly from these files, run the following commands in a fresh environment.

```bash
python -m pip install -r requirements-reference.txt
python DRAL/scripts/check_reference.py --plot
```

Use `python DRAL/scripts/check_reference.py` for the numerical checks alone. After Step 00, `python DRAL/scripts/check_reference.py --with-images` also draws Figures 4, 5 and S1–S4. These plots go to `DRAL/figures/reference/`. The checks cover the 44 task–method results, 16 study–method means, 80 section AUROCs, subject averages and confidence intervals, mouse program trends and both paired tests.

| Endpoint | Unit | DRAL result |
| --- | --- | --- |
| Sensitivity group in GSE131984, GSE163836 and GSE140440 | Equal study weights | AUROC 0.942, F1 0.892 |
| Palbociclib in GSE298567 | Seven breast cancer models | AUROC 0.709, F1 0.674 |
| Human tumor versus mouse host | Four xenograft mice | Palbociclib AUROC 0.986 |
| SCC versus other eligible tissue | Ten patients | Palbociclib AUROC 0.877 |
| Tumor core minus invasive edge within SCC | Ten paired patients | Mean difference 0.051 |

Single-cell labels describe experimental populations. Spatial AUROC measures agreement with species or histological annotations. Compare retrained ensembles with [task-level estimates](DRAL/reference/benchmark/task_metrics.csv) and individual fits with the [five-seed summary](DRAL/reference/benchmark/table_s7.csv).

## Attribution

DRAL code is available under the [MIT license](LICENSE). Please cite [scDEAL](https://doi.org/10.1038/s41467-022-34277-7), [SCAD](https://doi.org/10.1002/advs.202204113), [SpaRx](https://doi.org/10.1093/bib/bbad338) and the relevant [data providers](docs/DATA_SOURCES.md) when using their work.
