"""Calibrate drug responses and rank genes after adjusting for cancer type."""
import csv
import zipfile

from step01_extract_gdsc_assays import SPATIAL_DRUGS

from config import (ASSAYS, CCLE, DRUGS, EXCLUDE, GDSC, N_GENES, SPLIT_SEED,
                    bulk_path, require, write)
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

COMPOUND = {"palbociclib": "PD-0332991", "paclitaxel": "Paclitaxel", "plx4720": "PLX4720"}
GDSC_RNA = GDSC / "rnaseq_merged_20260323.zip"
GDSC_TABLE = "rnaseq_merged_rsem_tpm_20260323.csv"
CCLE_RNA = CCLE / "CCLE_RNAseq_rsem_genes_tpm_20180929.txt.gz"

# Map Cellosaurus aliases to GDSC names and CVCL accessions.
ALIASES = {"786O": ("7860", "CVCL_1051"), "NIHOVCAR3": ("OVCAR3", "CVCL_0465"),
           "NCIH3255": ("H3255", "CVCL_6831"), "WM793": ("WM793B", "CVCL_8787")}
RENAME = {key: value[0] for key, value in ALIASES.items()}


def normalize(names):
    return names.str.upper().str.replace("[^A-Z0-9]", "", regex=True)


def roster(drug, g1, g2, ccle, gd_ids, cc_ids):
    # Require an expression profile and prefer GDSC2 for lines measured in both screens.
    parts = []
    for domain, assays in (("GDSC2", g2), ("GDSC1", g1)):
        usable = assays.loc[assays.DRUG_NAME.eq(drug) & assays.SANGER_MODEL_ID.isin(gd_ids)]
        names = usable.groupby("SANGER_MODEL_ID").CELL_LINE_NAME.first()
        rows = pd.DataFrame({"key": names.index, "cell_line_name": names.values})
        rows["domain"] = domain
        rows["norm_name"] = normalize(rows.cell_line_name)
        if domain == "GDSC1":
            anchor = parts[0]
            duplicate = rows.key.isin(anchor.key) | rows.norm_name.isin(anchor.norm_name)
            rows = rows.loc[~duplicate]
        parts.append(rows)
    frame = pd.concat(parts, ignore_index=True)
    if drug in COMPOUND:
        measured = ccle.loc[ccle.Compound.eq(COMPOUND[drug]), "CCLE Cell Line Name"]
        names = sorted(set(measured).intersection(cc_ids))
        rows = pd.DataFrame({"key": names, "cell_line_name": names, "domain": "CCLE"})
        rows["norm_name"] = normalize(rows.key.str.split("_").str[0])
        frame = pd.concat([frame, rows.loc[~rows.norm_name.isin(frame.norm_name)]], ignore_index=True)
    frame["sample_id"] = frame.domain + "." + frame.key
    frame = frame[["sample_id", "domain", "cell_line_name", "norm_name", "key"]]
    require(frame.sample_id.is_unique and frame.norm_name.ne("").all(), "Invalid IDs")
    # Split by normalized name and stratify by source, keeping all measurements of a line together.
    groups = frame.drop_duplicates("norm_name").set_index("norm_name").domain
    train_val, test = train_test_split(groups.index, test_size=0.20, random_state=SPLIT_SEED, stratify=groups)
    train, val = train_test_split(train_val, test_size=0.15 / 0.80, random_state=SPLIT_SEED,
                                  stratify=groups.loc[train_val])
    for part, names in [("train", train), ("validation", val), ("test", test)]:
        frame.loc[frame.norm_name.isin(names), "part"] = part
    require(frame.part.notna().all() and frame.groupby("norm_name").part.nunique().max() == 1, drug)
    return frame


def cohort(frame, acc):
    # Apply cohort exclusions after the drug-level split so the remaining lines keep their assignments.
    frame = frame.loc[~frame.norm_name.isin(EXCLUDE[acc])].copy()
    ccle = frame.domain.eq("CCLE")
    frame.loc[ccle, "norm_name"] = frame.loc[ccle, "norm_name"].replace(RENAME)
    duplicate = ccle & frame.norm_name.isin(frame.loc[~ccle, "norm_name"])
    frame = frame.loc[~duplicate].reset_index(drop=True)
    require(frame.groupby("norm_name").part.nunique().max() == 1, "Cross-partition identity")
    require(not set(frame.norm_name) & EXCLUDE[acc], "Target overlap")
    return frame


def expressions(rosters):
    # Read only the required profiles in chunks, preserving the GDSC log2(TPM + 1) scale.
    all_rows = pd.concat(rosters.values())
    gd_ids = set(all_rows.loc[all_rows.domain != "CCLE", "key"])
    cc_ids = set(all_rows.loc[all_rows.domain == "CCLE", "key"])
    with zipfile.ZipFile(GDSC_RNA) as zf:
        with zf.open(GDSC_TABLE) as handle:
            ids = handle.readline().decode().strip().split(",")[3:]
            names = ["symbol", "ensg", "gene_id"] + ids
            for _ in range(3):
                handle.readline()
            chunks = pd.read_csv(handle, names=names, header=None, usecols=["symbol", "ensg"] + sorted(gd_ids),
                                 chunksize=1500, dtype={key: "float32" for key in gd_ids})
            gd = pd.concat(chunks, ignore_index=True)
    symbols = gd.pop("symbol").str.strip()
    ensg = gd.pop("ensg").str.split(".", regex=False).str[0]
    valid = symbols.notna() & symbols.ne("")
    mapping = pd.Series(symbols[valid].to_numpy(), index=ensg[valid]).groupby(level=0).first()
    gd = gd.fillna(0).groupby(symbols.where(valid), sort=False).mean()
    print("GDSC", gd.shape, flush=True)
    cc = pd.read_csv(CCLE_RNA, sep="\t",
                     usecols=["gene_id"] + sorted(cc_ids), dtype={key: "float32" for key in cc_ids})
    genes = cc.pop("gene_id").str.split(".", regex=False).str[0].map(mapping)
    cc = np.log2(cc.fillna(0).groupby(genes, sort=False).sum().clip(lower=0) + 1)
    print("CCLE", cc.shape, flush=True)
    return gd, cc


def ccle_metric(drug, table):
    sub = table.loc[table.Compound == COMPOUND.get(drug)]
    names = sub["CCLE Cell Line Name"].str.split("_").str[0]
    names = normalize(names).replace(RENAME)
    require(names.is_unique, "Ambiguous CCLE records")
    return sub.ActArea.groupby(names).mean()


def dose_metric(g2, frame, *, include_paired=False):
    # Lower AUC percentiles within a dose range indicate greater sensitivity.
    # Round minima to one significant digit to group values such as 0.003906 and 0.004002.
    domains = ["GDSC1", "GDSC2"] if include_paired else ["GDSC2"]
    train_ids = frame.loc[frame.domain.isin(domains) & frame.part.eq("train"), "key"]
    d = g2.loc[g2.SANGER_MODEL_ID.isin(frame.key)].copy()
    d["fit"] = d.SANGER_MODEL_ID.isin(train_ids)
    d["lower"] = d.MIN_CONC.map(lambda x: float(f"{x:.1g}"))
    d["upper"] = d.MAX_CONC
    for (code, low, high), rows in d.groupby(["DRUG_ID", "lower", "upper"]):
        pool = rows.loc[rows.fit]
        level = "range"
        if len(pool) < 10:
            pool = d.loc[d.fit & d.DRUG_ID.eq(code) & d.upper.eq(high)]
            level = "same_max"
        if len(pool) < 10:
            pool = d.loc[d.fit & d.DRUG_ID.eq(code)]
            level = "same_drug_id"
        require(len(pool) >= 10, "Too few training curves")
        ref = np.sort(pool.AUC.to_numpy())
        left = np.searchsorted(ref, rows.AUC, side="left")
        right = np.searchsorted(ref, rows.AUC, side="right")
        d.loc[rows.index, "percentile"] = (left + right) / (2 * len(ref))
        d.loc[rows.index, "reference"] = level
        d.loc[rows.index, "fit_n"] = len(ref)
    require(d.percentile.between(0, 1).all(), "Bad percentile")
    return d.groupby("SANGER_MODEL_ID").percentile.mean(), d


def calibrate(frame, drug, g1, g2, ccle):
    # Use the median response percentile among GDSC2 training lines as the cutoff.
    train = frame.part.eq("train")
    anchor = frame.domain.eq("GDSC2")
    ref = frame.loc[train & anchor, ["key", "norm_name", "sample_id"]].copy()
    ref["auc"] = ref.key.map(g2)
    cutoff = float(ref.auc.median())
    ref["sensitive"] = (ref.auc <= cutoff).astype(int)
    values = frame.loc[anchor, "key"].map(g2)
    frame.loc[anchor, "response_class"] = (values <= cutoff).astype(int)
    frame.loc[anchor, "raw_metric"] = values
    frame.loc[anchor, "continuous_response"] = (ref.auc.mean() - values) / ref.auc.std()
    audit = {"GDSC2_training_median": cutoff, "GDSC2_train": len(ref)}
    for platform in ("GDSC1", "CCLE"):
        subset = frame.domain.eq(platform)
        if not subset.any():
            continue
        if platform == "GDSC1":
            paired = ref.assign(metric=ref.key.map(g1)).dropna()
            values = frame.loc[subset, "key"].map(g1)
            direction = -1
        else:
            # Omit ambiguous Sanger ID matches when fitting the CCLE calibration.
            unambiguous = ~frame.norm_name.duplicated(keep=False)
            unique = ref[ref.index.isin(frame.index[unambiguous])]
            paired = unique.assign(metric=unique.norm_name.map(ccle)).dropna()
            values = frame.loc[subset, "norm_name"].map(ccle)
            direction = 1
        require(paired.sensitive.nunique() == 2 and paired.metric.std() > 0, platform)
        center, scale = paired.metric.mean(), paired.metric.std()
        x = direction * (paired.metric.to_numpy() - center) / scale
        lr = LogisticRegression(random_state=SPLIT_SEED).fit(x[:, None], paired.sensitive)
        require(lr.coef_[0, 0] > 0, "Check sensitivity direction")
        z = direction * (values.to_numpy() - center) / scale
        frame.loc[subset, "raw_metric"] = values
        frame.loc[subset, "continuous_response"] = z
        frame.loc[subset, "response_class"] = lr.predict(z[:, None])
        audit[platform] = dict(center=center, scale=scale, slope=lr.coef_[0, 0],
                               intercept=lr.intercept_[0], train_ids=paired.sample_id.tolist())
    require(np.isfinite(frame[["raw_metric", "response_class", "continuous_response"]]).all().all(), drug)
    frame["response_class"] = frame.response_class.astype(int)
    return audit


def candidate_genes(frame, gd, cc):
    # Require sufficient detection in the training lines of every contributing platform.
    train = frame.part.eq("train")
    gd_train = frame.loc[train & frame.domain.ne("CCLE")]
    cc_train = frame.loc[train & frame.domain.eq("CCLE")]
    expr = gd[gd_train.key]
    keep = (expr >= 1.0).mean(axis=1).ge(0.10) & expr.max(axis=1).gt(expr.min(axis=1))
    if len(cc_train):
        ce = cc[cc_train.key]
        measured = (ce >= 1.0).mean(axis=1).ge(0.10) & ce.max(axis=1).gt(ce.min(axis=1))
        keep &= measured.reindex(keep.index, fill_value=False)
    expr = expr.loc[keep]
    require(len(expr) >= N_GENES, "Insufficient genes after filtering")
    return sorted(expr.index)


def partial_ranking(frame, gd, candidates):
    # Center ranks within cancer types to obtain residuals from a categorical regression.
    train = frame.loc[frame.part.eq("train") & frame.domain.ne("CCLE")]
    require(train.cancer.notna().all(), "Missing cancer type")
    group = pd.get_dummies(train.cancer, dtype=float).to_numpy()
    projection = group / np.sqrt(group.sum(axis=0))
    y = rankdata(train.continuous_response)
    y -= projection @ (projection.T @ y)
    expr = gd.loc[candidates, train.key]
    rho = []
    for offset in range(0, len(expr), 1024):
        ranks = rankdata(expr.iloc[offset:offset + 1024].to_numpy(), axis=1)
        ranks -= (ranks @ projection) @ projection.T
        den = np.linalg.norm(ranks, axis=1) * np.linalg.norm(y)
        rho.extend(np.divide(ranks @ y, den, out=np.zeros_like(den), where=den > 1e-8))
    table = pd.DataFrame({"gene": candidates, "rho": rho, "abs_rho": np.abs(rho)})
    return table.sort_values(["abs_rho", "gene"], ascending=[False, True], ignore_index=True)


def save(acc, frame, rank, gd, cc, calibration, *, output=None):
    folder = output if output is not None else bulk_path(acc).parent
    folder.mkdir(parents=True, exist_ok=True)
    split = {"source_" + part: frame.index[frame.part.eq(part)].tolist()
             for part in ("train", "validation", "test")}
    write(folder / "split.json", split)
    write(folder / "calibration.json", calibration)
    frame.to_csv(folder / "metadata.csv", index=False)
    rank.to_csv(folder / "ranking.csv", index=False)
    genes = rank.gene.iloc[:N_GENES].to_numpy(str)
    x = np.empty((len(frame), N_GENES), dtype=np.float32)
    for platform, mask in [(gd, frame.domain.ne("CCLE")), (cc, frame.domain.eq("CCLE"))]:
        if mask.any():
            x[mask] = platform.loc[genes, frame.loc[mask, "key"]].to_numpy().T
    require(np.isfinite(x).all() and x.min() >= 0 and len(set(genes)) == N_GENES, acc)
    y = frame.response_class.to_numpy(np.int64)
    require(all(set(y[part]) == {0, 1} for part in split.values()), acc)
    np.savez(folder / "source.npz", expression_as_archived=x, response_class=y, sample_ids=frame.sample_id.to_numpy(str),
             continuous_response=frame.continuous_response.to_numpy(np.float32), genes=genes,
             train=split["source_train"], val=split["source_validation"], test=split["source_test"],
             ccle_measured=np.isin(genes, cc.index))


def build_rosters(g1, g2, drugs):
    ccle = pd.read_csv(CCLE / "CCLE_NP24.2009_Drug_data_2015.02.24.csv")
    with zipfile.ZipFile(GDSC_RNA) as archive, archive.open(GDSC_TABLE) as handle:
        gd_ids = set(handle.readline().decode().strip().split(",")[3:])
    cc_ids = set(pd.read_csv(CCLE_RNA, sep="\t", nrows=0).columns)
    rosters = {drug: roster(drug, g1, g2, ccle, gd_ids, cc_ids)
               for drug in sorted(set(drugs))}
    return ccle, rosters


def quality(gd, cc):
    with zipfile.ZipFile(GDSC_RNA) as zf, zf.open(GDSC_TABLE) as stream:
        ids, _, providers = [next(csv.reader([stream.readline().decode()])) for _ in range(3)]
    require(providers[0] == "data_source", "GDSC provider header")
    provider = dict(zip(ids[3:], providers[3:], strict=True))
    blocks = []
    for platform, matrix in [("GDSC", gd), ("CCLE", cc)]:
        block = pd.DataFrame({"detected": (matrix > 0).sum(), "mean_log2": matrix.mean()})
        block["platform"] = platform
        block["provider"] = block.index.map(provider) if platform == "GDSC" else "CCLE"
        blocks.append(block)
    return pd.concat(blocks, verify_integrity=True)



def prepare_source(frame, drug, first, second, ccle, stats):
    frame = frame.join(stats, on="key", validate="many_to_one")
    require(frame.provider.notna().all(), drug)
    for name, table in [("GDSC1", first), ("GDSC2", second)]:
        cancer = table.groupby("SANGER_MODEL_ID").CANCER_TYPE.first()
        mask = frame.domain.eq(name)
        frame.loc[mask, "cancer"] = frame.loc[mask, "key"].map(cancer)

    # Set each platform cutoff at half the median detected gene count in its training lines.
    medians = frame.loc[frame.part.eq("train")].groupby("platform").detected.median()
    frame["cutoff"] = frame.platform.map(medians) * 0.5
    frame["keep"] = frame.detected.ge(frame.cutoff)
    kept = frame.loc[frame.keep].reset_index(drop=True)
    score2, curves = dose_metric(second, kept)
    if drug in SPATIAL_DRUGS:
        score1, curves1 = dose_metric(first, kept, include_paired=True)
        curves = pd.concat([curves1.assign(platform="GDSC1"), curves.assign(platform="GDSC2")])
    else:
        require(first.DRUG_ID.nunique() == 1 and first.MAX_CONC.nunique() == 1, drug)
        score1 = first.groupby("SANGER_MODEL_ID").AUC.mean()
    audit = calibrate(kept, drug, score1, score2, ccle_metric(drug, ccle))
    audit["GDSC2_metric"] = "training_percentile"
    if drug in SPATIAL_DRUGS:
        audit["GDSC1_metric"] = "training_percentile"
    return kept, audit, curves, frame


def main():
    drugs = {**DRUGS, **{name: drug for drug, name in SPATIAL_DRUGS.items()}}
    first, second = [
        pd.concat([pd.read_csv(ASSAYS / f"GDSC{i}{suffix}.csv") for suffix in ("", "_spatial")],
                  ignore_index=True) for i in (1, 2)
    ]
    ccle, rosters = build_rosters(first, second, drugs.values())
    frames = {name: cohort(rosters[drug], name) for name, drug in drugs.items()}
    gd, cc = expressions(frames)
    stats = quality(gd, cc)
    for name, drug in drugs.items():
        frame, audit, curves, qc = prepare_source(
            frames[name], drug, first.loc[first.DRUG_NAME.eq(drug)],
            second.loc[second.DRUG_NAME.eq(drug)], ccle, stats)
        candidates = candidate_genes(frame, gd, cc)
        rank = partial_ranking(frame, gd, candidates)
        save(name, frame, rank, gd, cc, audit)
        folder = bulk_path(name).parent
        qc.to_csv(folder / "sample_qc.csv", index=False)
        curves.to_csv(folder / "dose.csv", index=False)
        print(name, drug, len(frame), "samples,", len(rank), "candidates", flush=True)


if __name__ == "__main__":
    main()
