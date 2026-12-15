# Data sources and input formats

| Input | Original source |
| --- | --- |
| Bulk cell-line expression and treatment response | [GDSC bulk downloads](https://www.cancerrxgene.org/downloads/bulk_download), [CCLE / DepMap](https://depmap.org/portal/download/all/), [CCLE drug assays](https://data.broadinstitute.org/ccle/CCLE_NP24.2009_Drug_data_2015.02.24.csv) |
| Paclitaxel single-cell cohort | [GEO GSE163836](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE163836) |
| Palbociclib single-cell cohort | [GEO GSE131984](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131984) |
| Single-cell drug response in breast cancer models | [GEO GSE298567](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298567) |
| SCC9 cisplatin single-cell cohort | [ArrayExpress E-MTAB-15148](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-15148) |
| SHH medulloblastoma xenograft spatial transcriptomes | [ArrayExpress E-MTAB-11720](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-11720), [Vo et al. Zenodo deposit](https://doi.org/10.5281/zenodo.7793566) |
| Oral squamous cell carcinoma spatial transcriptomes | [GEO GSE208253](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE208253), [Arora et al. Figshare deposit](https://doi.org/10.6084/m9.figshare.20304456.v1) |

The [experiment configuration](../coral/configs/transfer_experiment.json) points to locally prepared inputs for GSE163836, GSE131984, and GSE208253. The data layouts used by the entry points are:

- **Bulk NPZ.** `expression_as_archived` holds samples by genes, `response_class` contains the binary drug response labels, and `sample_ids` and `genes` identify the rows and columns. The loader uses the prefix `CCLE.` for CCLE rows.
- **Single-cell NPZ.** `expression_as_archived` holds cells by genes, with `cell_ids` and an ordered `genes` array identical to the source panel. Split JSON files contain zero-based row indices in `source_train`, `source_validation`, `source_test`, `target_adaptation`, and `target_evaluation`. Use disjoint target adaptation and evaluation sets.
- **Spatial expression.** Provide SciPy sparse panel counts, the ordered `genes.npy` for GSE208253, `spots.csv` with `section` and `barcode` for GSE208253, and a `barcodes.npy` per E-MTAB-11720 section. For context scoring and evaluation, align the coordinates and tissue annotations by section and barcode. The [spatial loader](../coral/src/spatial_panel_io.py) and [evaluation script](../coral/src/evaluate_frozen_spatial_context.py) specify the expected paths and columns.
