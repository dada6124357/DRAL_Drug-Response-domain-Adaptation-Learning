"""Test Hallmark enrichment at both ends of each gene-score ranking."""
from pathlib import Path

from config import DRUGS, INPUTS, N_GENES, OUT, PROJECT, read, require
import numpy as np
import pandas as pd
from scipy import stats

REFERENCE = PROJECT / "data/fig3_reference"
BIOLOGY = OUT / "biology"
FIG3_TASKS = ("GSE131984", "GSE163836", "GSE140440_DU145")
N_QUERY = 150


def load_hallmark_gmt_fixed(gmt_path: Path) -> dict[str, set[str]]:
    """Read GMT genes from column three onward, allowing an empty description."""
    gene_sets = {}
    for line in gmt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = line.split("\t")
        if len(raw) >= 3:
            name = raw[0].strip()
            genes = {g.strip() for g in raw[2:] if g.strip()}
            if name and genes:
                gene_sets[name] = genes
    return gene_sets


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=np.float64)
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    fdr = ranked * n / np.arange(1, n + 1)
    fdr = np.minimum.accumulate(fdr[::-1])[::-1]
    out = np.empty_like(fdr)
    out[order] = np.clip(fdr, 0.0, 1.0)
    return out


def run_ora(query_genes: set[str], background_genes: set[str], gene_sets: dict[str, set[str]], label: str) -> pd.DataFrame:
    q = query_genes & background_genes
    N = len(background_genes)
    K = len(q)
    rows = []
    for pname, gset in sorted(gene_sets.items()):
        bg_term = gset & background_genes
        M = len(bg_term)
        if M < 3:
            continue
        ov = q & bg_term
        k = len(ov)
        pval = float(stats.hypergeom.sf(k - 1, N, M, K))
        a, b, c, d = k, K - k, M - k, N - K - M + k
        odds = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5)) if (b == 0 or c == 0) else (a * d) / (b * c)
        rows.append({
            "analysis": label, "pathway": pname, "overlap_n": k, "query_n": K,
            "term_in_bg_n": M, "bg_n": N, "odds_ratio": float(odds),
            "pvalue": pval, "genes": ";".join(sorted(ov)),
        })
    require(rows, f'{label}: no Hallmark terms with at least three panel genes')
    df = pd.DataFrame(rows)
    df["fdr"] = bh_fdr(df["pvalue"].to_numpy())
    return df.sort_values(["fdr", "pvalue", "pathway"]).reset_index(drop=True)


def gene_correlations(task, predictions):
    """Match scores to held-out cell IDs and assign zero correlation to constant genes."""
    folder = INPUTS / task
    indices = read(folder / "split.json")["target_evaluation"]
    with np.load(folder / "expression.npz") as data:
        ids = data["cell_ids"][indices]
        genes = data["genes"]
        expression = data["expression_as_archived"][indices]
    cells = predictions.loc[predictions.task.eq(task)].set_index("cell_id", verify_integrity=True)
    require(len(cells) == len(ids) and cells.index.isin(ids).all(), task + " cell IDs")
    require(len(set(genes)) == len(genes) == N_GENES and cells.panel.eq(N_GENES).all(), task + " panel")
    scores = cells.loc[ids, "ensemble_z"].to_numpy(float)
    require(np.isfinite(scores).all() and np.ptp(scores) > 0, task + " scores")
    require(np.isfinite(expression).all(), task + " expression")
    correlations = np.zeros(len(genes))
    for j in np.flatnonzero(np.ptp(expression, axis=0) > 0):
        correlations[j] = stats.spearmanr(expression[:, j], scores).statistic
    ranked = pd.DataFrame({"task": task, "gene": genes, "spearman_r": correlations})
    return ranked.sort_values(["spearman_r", "gene"], ascending=[False, True], ignore_index=True)


def main():
    gene_sets = load_hallmark_gmt_fixed(REFERENCE / "MSigDB_Hallmark_2020.gmt")
    predictions = pd.read_csv(OUT / "cell_predictions.csv", usecols=["task", "cell_id", "panel", "ensemble_z"])
    rankings, tests = [], []
    for task in FIG3_TASKS:
        ranked = gene_correlations(task, predictions)
        rankings.append(ranked)
        background = set(ranked.gene)
        drug = DRUGS[task.split("_")[0]].capitalize()
        for direction, query in (("top", ranked.head(N_QUERY)), ("low", ranked.tail(N_QUERY))):
            label = f"{task}_{drug}_{direction}{N_QUERY}"
            result = run_ora(set(query.gene), background, gene_sets, label)
            result["task"] = task
            result["drug"] = drug
            result["direction"] = direction
            result["n_eval"] = int(predictions.task.eq(task).sum())
            # Keep all significant terms tied for the lowest FDR in each direction.
            result["in_fig3a"] = result.fdr.lt(0.05) & result.fdr.eq(result.fdr.min())
            tests.append(result)
            print(label, "tested", len(result), "FDR < 0.05", result.fdr.lt(0.05).sum(),
                  "shown", result.in_fig3a.sum())

    BIOLOGY.mkdir(parents=True, exist_ok=True)
    pd.concat(rankings, ignore_index=True).to_csv(BIOLOGY / "sc_gene_correlations.csv", index=False)
    pd.concat(tests, ignore_index=True).to_csv(BIOLOGY / "hallmark_ora_all.csv", index=False)


if __name__ == "__main__":
    main()
