# Data sources and file layout

Run [Step 00](../DRAL/scripts/step00_prepare_inputs.py) from the repository root. It reads the [manifest](inputs.csv) and restores 32 input files and seven source files from the three comparator projects. All paths in the manifest start at `DRAL/`. The manifest gives the exact file sizes, SHA-256 digests, image dimensions and sources used here.

| Release asset | Inputs | Destination under `DRAL/` |
| --- | ---: | --- |
| `DRAL-bulk.zip` | 3 | `src/GDSC/` |
| `DRAL-single-cell.zip` | 6 | `data/single_cell/` and `data/fig3_reference/` |
| `DRAL-spatial.zip` | 21 | `data/spatial/` |

The three ZIPs use the release tag `data-v1`. Step 00 downloads the remaining two inputs, CCLE expression and drug activity, directly from the Broad Institute. To use local copies, place the ZIPs in `release_assets/` at the repository root and both CCLE files in `DRAL/src/CCLE/`. Keep the original names and leave the expression file compressed. Step 00 verifies existing files before use. Original study data and upstream software retain their respective terms. The MIT license covers the DRAL code.

## Bulk inputs

The two GDSC workbooks and the Cell Model Passports RNA-seq archive are credited to Genome Research Limited. The archive preserves the three original files byte for byte. See [DepMap at Sanger](https://depmap.sanger.ac.uk/), its [data usage policy](https://depmap.sanger.ac.uk/documentation/data-usage-policy/) and [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The two legacy CCLE files come from the Broad Institute's [Cancer Cell Line Encyclopedia](https://sites.broadinstitute.org/ccle/datasets). See [Barretina et al.](https://doi.org/10.1038/nature11003) and [Ghandi et al.](https://doi.org/10.1038/s41586-019-1186-3).

| Destination | Source |
| --- | --- |
| `src/GDSC/GDSC1_fitted_dose_response_27Oct23.xlsx` | [GDSC1 fitted curves](https://cmp.cog.sanger.ac.uk/download/GDSC1_fitted_dose_response_27Oct23.xlsx) |
| `src/GDSC/GDSC2_fitted_dose_response_27Oct23.xlsx` | [GDSC2 fitted curves](https://cmp.cog.sanger.ac.uk/download/GDSC2_fitted_dose_response_27Oct23.xlsx) |
| `src/GDSC/rnaseq_merged_20260323.zip` | [Cell Model Passports](https://cellmodelpassports.sanger.ac.uk/downloads), [merged RNA-seq](https://cog.sanger.ac.uk/cmp/download/rnaseq_merged_20260323.zip), RSEM TPM. Keep the archive intact with member `rnaseq_merged_rsem_tpm_20260323.csv`. |
| `src/CCLE/CCLE_RNAseq_rsem_genes_tpm_20180929.txt.gz` | [Broad Institute CCLE expression (RSEM TPM)](https://data.broadinstitute.org/ccle/CCLE_RNAseq_rsem_genes_tpm_20180929.txt.gz) |
| `src/CCLE/CCLE_NP24.2009_Drug_data_2015.02.24.csv` | [Broad Institute CCLE drug activities](https://data.broadinstitute.org/ccle_legacy_data/pharmacological_profiling/CCLE_NP24.2009_Drug_data_2015.02.24.csv) |

The scripts use the dated releases above. The GDSC2 response percentile is anchored to training curves within dose ranges. GDSC1 and CCLE contribute response measurements from additional lines. Gene ranks use the residual association between ranked GDSC expression and response after adjustment for cancer type. The fitted dose-response files suffice for Step 1.

## Single cells and Hallmark terms

The single-cell archive contains the GEO supplementary files and the Hallmark library. For a manual reconstruction, keep the two RAW tar archives intact. The fixed barcodes and partitions for SUM159 and FC-IBC-02 are in [resources/annotations](../DRAL/resources/annotations). Cell labels indicate membership of the experimental group.

| Source | Destination and group definition |
| --- | --- |
| [GSE131984](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131984), [Ge et al.](https://doi.org/10.1038/s41467-020-16170-3) | Put `GSE131984_scRNA_counts.txt.gz` and `GSE131984_scRNA_metadata.txt.gz` in `data/single_cell/GSE131984/raw/`. Pre and DMSO versus Pal. |
| [GSE163836](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE163836), [Stevens et al.](https://doi.org/10.1158/0008-5472.CAN-22-0423) | `data/single_cell/GSE163836/GSE163836_IBC_sc10x_raw_counts.RData.gz`. GSM4988075 versus GSM4988077. |
| [GSE140440](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140440), [Schnepp et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7483674/) | `data/single_cell/GSE140440/GSE140440_RAW.tar`. Sensitive versus resistant DU145 and PC3, analyzed separately. |
| [GSE298567](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298567), [Migliaccio et al.](https://doi.org/10.1038/s41523-025-00803-1) | `data/single_cell/GSE298567/GSE298567_RAW.tar`. PDS versus PDR for each of seven models. |
| [Enrichr Hallmark 2020](https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020) | `data/fig3_reference/MSigDB_Hallmark_2020.gmt`. Use tab-delimited term, description and genes. Keep the second column even when empty. |

## Spatial counts and images

- [Vo et al.](https://doi.org/10.1186/s13073-023-01185-4), [E-MTAB-11720](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-11720) and [Zenodo 7793566](https://doi.org/10.5281/zenodo.7793566). The data are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Download `Visium_rawdata_MB.zip`. For A1, B1, C1 and D1, extract `Visium_rawdata_MB/Visium8_<section>_Hybrid/filtered_feature_bc_matrix.h5` to `data/spatial/E_MTAB_11720/<section>.h5`. The four sections come from distinct animals of the same xenograft lineage. The included annotations align the published species and tumor program scores by barcode.
- [Arora et al.](https://doi.org/10.1038/s41467-023-40271-4), [GSE208253](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE208253) and [Figshare 20304456](https://doi.org/10.6084/m9.figshare.20304456.v1). Place the GEO archive at `data/spatial/GSE208253_RAW.tar`. [Patient assignments](../DRAL/resources/spatial/GSE208253_patients.csv) follow the original Supplementary Table 1. The evaluation files preserve the pathology and core or edge assignments. Sections 7 and 8 belong to P7, and sections 9 and 10 belong to P8.
- Plotting uses the high-resolution H&E PNG in the original coordinate frame. Save each section's unmodified high-resolution image as `data/spatial/tissues/E_MTAB_11720/A1/histology.png` or `data/spatial/tissues/GSE208253/sample_1/histology.png`, replacing the section ID as appropriate. Use the original tissue images from the study archives or the matching high-resolution spatial image layers. Match the dimensions in the manifest before plotting. Step 19 uses A1, C1, D1, sample_2, sample_4 and sample_7. Supplementary plots use all 16 images.
- The included section manifests store count checksums and the coordinate scaling factors. Step 14 checks the input matrices and aligns spatial barcodes. Step 15 uses counts, coordinates and the subject map. Steps 16–17 join tissue and program annotations after scoring. Plots crop each section to a square field and share this geometry across maps.

## Attribution and comparator versions

Please cite the original studies above and the [GDSC](https://www.cancerrxgene.org/), [Cell Model Passports](https://cellmodelpassports.sanger.ac.uk/) and [CCLE](https://depmap.org/portal/) projects. The two spatial deposits record [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for [Vo et al.](https://doi.org/10.5281/zenodo.7793566) and [Arora et al.](https://doi.org/10.6084/m9.figshare.20304456.v1). The spatial inputs include section matrices and histology images. Coordinates and annotations are aligned by barcode. See [NCBI GEO data use](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html), [Liberzon et al.](https://doi.org/10.1016/j.cels.2015.12.004) and the [MSigDB license terms](https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp) for the single-cell data and gene sets.

Step 00 retrieves the imported Python modules directly from the following revisions. The manifest specifies the path and checksum for each module.

| Model | Upstream revision | Local directory under `DRAL/src/model_prototypes/` |
| --- | --- | --- |
| scDEAL | [c0efdbc](https://github.com/OSU-BMBL/scDEAL/tree/c0efdbca505e99a6b0293163fdf487cc7a96d1ad) | `scDEAL/scDEAL/` |
| SCAD | [fa14568](https://github.com/CompBioT/SCAD/tree/fa145688a989e20b45f7db9d8a502b96ab2807a2) | `SCAD/SCAD/` |
| SpaRx | [d8468d2](https://github.com/QSong-github/SpaRx/tree/d8468d2506dfa0019282863a80dc00896835967c) | `SpaRx/SpaRx/` |

## Reference outputs

[Single-cell outputs](../DRAL/reference/benchmark) include the averaged standardized score for each evaluation cell and method, the corresponding class, study summaries, held-out source means and Table S7. [Spatial outputs](../DRAL/reference/spatial) provide ensemble spot scores, tissue annotations, section AUROCs and subject-level summaries. [Biological results](../DRAL/reference/biology) include all tested Hallmark terms, mouse program summaries and paired patient contrasts. Generated training artifacts stay under the ignored local results directory.
