# DRAL

Drug Response Domain Adaptation Learning (DRAL) transfers drug response signatures from bulk cell lines to single cells and spatial transcriptomes. This repository accompanies **DRAL: Domain Adaptation for Drug Response Prediction across Bulk, Single-Cell and Spatial Transcriptomes**.

[Run from source data](#run-from-source-data) · [Verify reference results](#verify-reference-results) · [Data sources and versions](docs/DATA_SOURCES.md)

## Run from source data

Download the code and open a terminal in the directory containing this README. Run the commands below in order. We used Python 3.13.3 on Windows with PyTorch 2.6.0 and CUDA 12.4. The scripts use CUDA when available and fall back to the CPU. Start with a fresh Python environment. For the SpaRx benchmark, install R 4.5 and Seurat 5.3.0 and place Rscript on PATH or set the RSCRIPT environment variable to its full path. The reference checks below use Python only.

### 00 · Install dependencies and prepare inputs

```bash
python -m pip install -r requirements-benchmarks.txt
python DRAL/scripts/step00_prepare_inputs.py
```

Step 00 downloads the [study data](docs/DATA_SOURCES.md) from Sanger, Broad, NCBI GEO, Enrichr and Zenodo. It extracts four xenograft matrices and 16 tissue images. It verifies all 32 study inputs and eight pinned scDEAL, SCAD and SpaRx modules against the sizes and SHA-256 checksums in the [file manifest](docs/inputs.csv). A fresh installation downloads about 2.84 GB and uses about 3 GB of disk space, plus the environment and generated results.

The final message should read `Verified 40 files against docs/inputs.csv.` Run `python DRAL/scripts/step00_prepare_inputs.py --check` to check the installation offline. If a download fails, rerun Step 00 to reuse verified files, or use the [direct download links](docs/DATA_SOURCES.md#download-links) and rerun the same command.

For DRAL alone, add `--skip-models` to Step 00. This prepares all 32 study inputs, including CCLE. Run Step 00 again without that option before running the shared-panel controls or the five-method benchmark.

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

Step 04 fits the expression transform (LHRT) on training or adaptation profiles, trains the transfer model with CORAL, and selects each checkpoint by bulk validation AUROC. Evaluation cells query the expression neighborhood learned from adaptation cells. Step 05 aligns independent bulk test lines by ID and averages the five classifier margins for each line before computing AUROC. For single cells, it averages standardized scores across the five fits. The per-task file `DRAL/results/task_metrics.csv` reports target AUROC, AP and F1 alongside bulk `source_test_AUROC`.

**Table S3** · Compare `DRAL/results/source_test_mean.csv` with the [bulk ensemble reference](DRAL/reference/benchmark/source_test_mean.csv). The 11 AUROCs range from 0.729 to 0.791. EDR and BT474 round to 0.789 and 0.790 respectively.

For a first run, try `python DRAL/scripts/step04_train_dral.py --task GSE131984`. Run the full Step 04 before Step 05. The model settings and five seeds are in [config.py](DRAL/scripts/config.py).

### 06–09 · Optional shared-panel comparison

Steps 06–09 reproduce the shared-panel controls for Table S15A.

<details>
<summary>Recompute the shared-panel control</summary>

```bash
python DRAL/scripts/step06_train_scdeal.py
python DRAL/scripts/step07_train_scad.py
python DRAL/scripts/step08_train_sparx.py
python DRAL/scripts/step09_compare_models.py
```

</details>

### 10 · Draw Figure 2 from the reference results

```bash
python DRAL/scripts/step10_plot_fig2.py
```

Step 10 uses the included [five-method results](DRAL/experiments/review/reference_tables/benchmark.csv) to plot the AUROCs and component comparisons. To draw the figure from new fits, follow the [benchmark workflow](#figure-2-and-component-comparisons) after Step 16.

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

Step 16 joins tissue annotations to the predictions. It calculates section AUROCs and averages repeated sections within each patient before estimating cohort means and bootstrap intervals. Step 17 ranks genes within tumor regions after adjustment for total human UMI counts. It averages section correlations within each subject before calculating the cohort mean (Table S8). In oral carcinoma, it compares the tumor core with the invasive edge and the squamous compartment with non-epithelial tissue (Table S10). If your spatial inputs predate the human UMI column, repeat Step 14 before Step 17. Step 18 combines the Step 11 and Step 17 results. Step 19 and the supplementary script use the original H&E images.

**Check**  Look in `DRAL/results/spatial/` for 80 section-level AUROCs and in `DRAL/results/biology/` for the two paired tests. The plots appear in `DRAL/figures/` when you run the plotting steps.

## Figure 2 and component comparisons

After Steps 00–05 and 13–16, follow the [benchmark commands](DRAL/experiments/review/README.md) to run DRAL, scDEAL, SCAD, SpaRx, CSGDA, four component comparisons and spatial controls. The benchmark has its own numbered scripts. Its Step 00 retrieves the pinned CSGDA modules and marker sets. Step 11 writes the manuscript figure to `DRAL/experiments/review/figures/`.

## Verify reference results

From the repository root, run the following commands on CPU with the included test data. The checks require no study downloads or model fitting.

```bash
python -m pip install -r requirements.txt
python DRAL/scripts/check_reference.py --plot
python DRAL/experiments/review/check_revision.py
```

The first command after installation checks the shared-panel controls, the spatial results and the Hallmark enrichment statistics. It writes Figures 2 and 3 to `DRAL/figures/reference/`. The last command verifies the bulk comparator AUROCs (Table S15D), recomputes AUROC, AP and F1 for 99 task–method combinations on 3,402 cells and redraws Figure 2 in `DRAL/experiments/review/figures/reference/`.

| Endpoint | Unit | DRAL result |
| --- | --- | --- |
| Sensitivity group in GSE131984, GSE163836 and GSE140440 | Equal study weights | AUROC 0.942, F1 0.892 |
| Palbociclib in GSE298567 | Seven breast cancer models | AUROC 0.709, F1 0.674 |
| Human tumor versus mouse host | Four xenograft mice | Palbociclib AUROC 0.986 |
| SCC versus other eligible tissue | Ten patients | Palbociclib AUROC 0.877 |
| Tumor core minus invasive edge within SCC | Ten paired patients | Mean difference 0.051 |

Single-cell labels describe experimental populations. Spatial AUROC measures agreement with species or histological annotations. Compare retrained ensembles with the [method-specific results](DRAL/experiments/review/reference_tables/benchmark.csv).

## Attribution

DRAL code is available under the [MIT license](LICENSE). Please cite [scDEAL](https://doi.org/10.1038/s41467-022-34277-7), [SCAD](https://doi.org/10.1002/advs.202204113), [SpaRx](https://doi.org/10.1093/bib/bbad338), [CSGDA](https://doi.org/10.1093/bioinformatics/btag726) and the relevant [data providers](docs/DATA_SOURCES.md) when using their work.
