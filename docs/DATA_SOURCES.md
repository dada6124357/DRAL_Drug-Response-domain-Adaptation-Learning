# Data sources and file layout

Run [Step 00](../DRAL/scripts/step00_prepare_inputs.py) from the repository root. It reads the [manifest](inputs.csv) and restores 32 input files and eight source files from the three comparator projects. All paths in the manifest start at `DRAL/`. The manifest gives the exact file sizes, SHA-256 digests, image dimensions and sources used here.

## Download links

Run `python DRAL/scripts/step00_prepare_inputs.py` to download and verify the inputs automatically. For manual setup, save the files at the paths below, then rerun Step 00. Keep the original compressed files intact. The `member` column in [inputs.csv](inputs.csv) identifies the files Step 00 extracts from the two spatial archives.

| Dataset | Direct downloads | Save under |
| --- | --- | --- |
| GDSC and Cell Model Passports | [GDSC1](https://cmp.cog.sanger.ac.uk/download/GDSC1_fitted_dose_response_27Oct23.xlsx) · [GDSC2](https://cmp.cog.sanger.ac.uk/download/GDSC2_fitted_dose_response_27Oct23.xlsx) · [RNA-seq](https://cog.sanger.ac.uk/cmp/download/rnaseq_merged_20260323.zip) | `DRAL/src/GDSC/` |
| CCLE | [Expression](https://data.broadinstitute.org/ccle/CCLE_RNAseq_rsem_genes_tpm_20180929.txt.gz) · [Drug activity](https://data.broadinstitute.org/ccle_legacy_data/pharmacological_profiling/CCLE_NP24.2009_Drug_data_2015.02.24.csv) | `DRAL/src/CCLE/` |
| GSE131984 | [Counts](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE131nnn/GSE131984/suppl/GSE131984_scRNA_counts.txt.gz) · [Metadata](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE131nnn/GSE131984/suppl/GSE131984_scRNA_metadata.txt.gz) | `DRAL/data/single_cell/GSE131984/raw/` |
| GSE163836 | [Counts](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE163nnn/GSE163836/suppl/GSE163836_IBC_sc10x_raw_counts.RData.gz) | `DRAL/data/single_cell/GSE163836/` |
| GSE140440 | [GEO TAR](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE140nnn/GSE140440/suppl/GSE140440_RAW.tar) | `DRAL/data/single_cell/GSE140440/` |
| GSE298567 | [GEO TAR](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE298nnn/GSE298567/suppl/GSE298567_RAW.tar) | `DRAL/data/single_cell/GSE298567/` |
| Hallmark 2020 | [Enrichr GMT](https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020) | `DRAL/data/fig3_reference/MSigDB_Hallmark_2020.gmt` |
| GSE208253 | [GEO TAR](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE208nnn/GSE208253/suppl/GSE208253_RAW.tar) | `DRAL/data/spatial/` |
| E-MTAB-11720 | [Visium_rawdata_MB.zip](https://zenodo.org/records/7793566/files/Visium_rawdata_MB.zip) | `release_assets/` at the repository root |

For an offline check, run `python DRAL/scripts/step00_prepare_inputs.py --check`. The GMT checksum uses the CRLF line endings of the study copy. Step 00 accepts LF or CRLF for this file. Original study data and upstream software retain their respective terms. The MIT license covers the DRAL code.

## Bulk inputs

The two GDSC workbooks and the Cell Model Passports RNA-seq archive are credited to Genome Research Limited. See [DepMap at Sanger](https://depmap.sanger.ac.uk/), its [data usage policy](https://depmap.sanger.ac.uk/documentation/data-usage-policy/) and [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The two legacy CCLE files come from the Broad Institute's [Cancer Cell Line Encyclopedia](https://sites.broadinstitute.org/ccle/datasets). See [Barretina et al.](https://doi.org/10.1038/nature11003) and [Ghandi et al.](https://doi.org/10.1038/s41586-019-1186-3).

The scripts use the two fitted dose-response workbooks dated 27 October 2023 and `rnaseq_merged_rsem_tpm_20260323.csv` inside the Cell Model Passports ZIP. Retain the original CCLE expression file dated 29 September 2018 and drug activity file dated 24 February 2015.

The GDSC2 response percentile is anchored to training curves within dose ranges. GDSC1 and CCLE contribute response measurements from additional lines. Gene ranks use the residual association between ranked GDSC expression and response after adjustment for cancer type.

## Single cells and Hallmark terms

Step 00 retrieves single-cell data from NCBI GEO and the Hallmark library from Enrichr. The fixed barcodes and partitions for SUM159 and FC-IBC-02 are in [resources/annotations](../DRAL/resources/annotations). Cell labels indicate membership of the experimental group.

| Source | Destination and group definition |
| --- | --- |
| [GSE131984](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131984), [Ge et al.](https://doi.org/10.1038/s41467-020-16170-3) | Put `GSE131984_scRNA_counts.txt.gz` and `GSE131984_scRNA_metadata.txt.gz` in `data/single_cell/GSE131984/raw/`. Pre and DMSO versus Pal. |
| [GSE163836](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE163836), [Stevens et al.](https://doi.org/10.1158/0008-5472.CAN-22-0423) | `data/single_cell/GSE163836/GSE163836_IBC_sc10x_raw_counts.RData.gz`. GSM4988075 versus GSM4988077. |
| [GSE140440](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140440), [Schnepp et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7483674/) | `data/single_cell/GSE140440/GSE140440_RAW.tar`. Sensitive versus resistant DU145 and PC3, analyzed separately. |
| [GSE298567](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298567), [Migliaccio et al.](https://doi.org/10.1038/s41523-025-00803-1) | `data/single_cell/GSE298567/GSE298567_RAW.tar`. PDS versus PDR for each of seven models. |
| [Enrichr Hallmark 2020](https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020) | `data/fig3_reference/MSigDB_Hallmark_2020.gmt`. Use tab-delimited term, description and genes. Keep the second column even when empty. |

## Spatial counts and images

- [Vo et al.](https://doi.org/10.1186/s13073-023-01185-4), [E-MTAB-11720](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-11720) and [Zenodo 7793566](https://doi.org/10.5281/zenodo.7793566). The data are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Step 00 reads the filtered HDF5 matrices and high-resolution images for A1, B1, C1 and D1 from `Visium_rawdata_MB.zip`. The four sections come from distinct animals of the same xenograft lineage. The included annotations link each barcode to its species assignment, human and mouse scores, and treatment arm.
- [Arora et al.](https://doi.org/10.1038/s41467-023-40271-4), [GSE208253](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE208253) and [Figshare 20304456](https://doi.org/10.6084/m9.figshare.20304456.v1). Step 00 extracts the 12 high-resolution images from `GSE208253_RAW.tar`. Step 14 reads the count matrices from the same TAR. [Patient assignments](../DRAL/resources/spatial/GSE208253_patients.csv) follow the original Supplementary Table 1. The evaluation files preserve the pathology and core or edge assignments. Sections 7 and 8 belong to P7, and sections 9 and 10 belong to P8.
- Step 00 saves each H&E image as `data/spatial/tissues/<dataset>/<section>/histology.png` in its original coordinate frame. Step 19 uses A1, C1, D1, sample_2, sample_4 and sample_7. Supplementary plots use all 16 images.
- The included section manifests store count checksums and the coordinate scaling factors. Step 14 checks the input matrices and aligns spatial barcodes. Step 15 uses counts, coordinates and the subject map. Steps 16–17 use the tissue annotations after scoring. Step 17 adjusts the within-tumor gene rankings for total human UMI counts from Step 14. Plots crop each section to a square field and share this geometry across maps.

## Attribution and comparator versions

Please cite the original studies above and the [GDSC](https://www.cancerrxgene.org/), [Cell Model Passports](https://cellmodelpassports.sanger.ac.uk/) and [CCLE](https://depmap.org/portal/) projects. The two spatial deposits record [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for [Vo et al.](https://doi.org/10.5281/zenodo.7793566) and [Arora et al.](https://doi.org/10.6084/m9.figshare.20304456.v1). The spatial inputs include section matrices and histology images. Coordinates and annotations are aligned by barcode. See [NCBI GEO data use](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html), [Liberzon et al.](https://doi.org/10.1016/j.cels.2015.12.004) and the [MSigDB license terms](https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp) for the single-cell data and gene sets.

Step 00 retrieves the imported Python modules directly from the following revisions. The manifest specifies the path and checksum for each module.

| Model | Upstream revision | Local directory under `DRAL/src/model_prototypes/` |
| --- | --- | --- |
| scDEAL | [c0efdbc](https://github.com/OSU-BMBL/scDEAL/tree/c0efdbca505e99a6b0293163fdf487cc7a96d1ad) | `scDEAL/scDEAL/` |
| SCAD | [fa14568](https://github.com/CompBioT/SCAD/tree/fa145688a989e20b45f7db9d8a502b96ab2807a2) | `SCAD/SCAD/` |
| SpaRx | [d8468d2](https://github.com/QSong-github/SpaRx/tree/d8468d2506dfa0019282863a80dc00896835967c) | `SpaRx/SpaRx/` |

The [CSGDA downloader](../DRAL/experiments/review/step00_fetch_csgda.py) retrieves four files from [commit fbf1ebe](https://github.com/yanfen-git/CSGDA-code/tree/fbf1ebef4eb89af2161cb3dbabdd5811dbc41454) and checks their SHA-256 digests.

## Reference outputs

[Method-specific predictions and comparisons](../DRAL/experiments/review/reference_tables) reproduce Figure 2. The same directory includes ensemble scores for the bulk test check (Table S15D). [Shared-panel outputs](../DRAL/reference/benchmark) include the averaged standardized score for each evaluation cell and method, the corresponding class, study summaries, bulk ensemble AUROCs (Table S3) and diagnostic results. [Spatial outputs](../DRAL/reference/spatial) provide ensemble spot scores, tissue annotations, section AUROCs and subject-level summaries. [Biological results](../DRAL/reference/biology) include single-cell and spatial Hallmark tests, adjusted spatial gene rankings and patient-level comparisons for Fig. 3C and D. Generated training artifacts stay under the ignored local results directory.
