"""
Deep dive: characterize the bimodality and the hard-question cluster.

Key questions:
1. Is the failure distribution genuinely bimodal (easy / hard), or continuous?
2. How "stable" is the hard-question cluster across model families?
3. Does improving from rank 20→1 mostly mean solving more "medium" questions
   or does it shrink the hard-question cluster itself?
4. What fraction of the performance gap between adjacent top models can be
   explained by the shared hard-question cluster vs unique easy wins?
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from pathlib import Path

DATA_DIR = Path("data/processed")
OUT_DIR = Path(".")

DATASETS = {
    "mmlu-pro": DATA_DIR / "mmlu-pro" / "M1.csv",
    "bbh+": DATA_DIR / "bbh+gpqa+ifeval+math+musr" / "M1.csv",
}
META_COLS = ["model", "created_date", "sha"]
TOP_K = 30   # wider window to see the gradient
HARD_THRESHOLD = 0.80   # question failed by ≥80% of top-K → "hard"
EASY_THRESHOLD = 0.20   # question failed by ≤20% of top-K → "easy"


def load_data(path):
    df = pd.read_csv(path)
    q_cols = [c for c in df.columns if c not in META_COLS]
    df["acc"] = df[q_cols].mean(axis=1)
    return df, q_cols


def analyze(ds_name, df, q_cols):
    df_sorted = df.sort_values("acc", ascending=False).reset_index(drop=True)
    N_total = len(q_cols)

    # ── 1. Full population failure rate distribution ──────────────────────────
    # Use ALL models to characterize question difficulty
    fail_rate_all = 1 - df[q_cols].mean(axis=0)  # (N,)

    # ── 2. Top-K failure profile ──────────────────────────────────────────────
    top = df_sorted.head(TOP_K)
    fail_mat_top = (1 - top[q_cols].values)  # (K, N)
    fail_rate_top = fail_mat_top.mean(axis=0)  # fraction of top-K failing

    hard_q = fail_rate_top >= HARD_THRESHOLD
    easy_q = fail_rate_top <= EASY_THRESHOLD
    medium_q = ~hard_q & ~easy_q

    print(f"\n{'='*60}")
    print(f"{ds_name} — question partitioning (top-{TOP_K})")
    print(f"{'='*60}")
    print(f"  Hard (≥{HARD_THRESHOLD:.0%} top models fail): {hard_q.sum():5d} / {N_total} ({hard_q.mean():.1%})")
    print(f"  Easy (≤{EASY_THRESHOLD:.0%} top models fail): {easy_q.sum():5d} / {N_total} ({easy_q.mean():.1%})")
    print(f"  Medium:                               {medium_q.sum():5d} / {N_total} ({medium_q.mean():.1%})")

    # ── 3. For each rank, decompose failures into hard / medium / easy ────────
    WINDOW = min(50, len(df_sorted))
    acc_vals, frac_hard, frac_med, frac_easy = [], [], [], []

    for i in range(WINDOW):
        model_fail = (1 - df_sorted.iloc[i][q_cols].values).astype(bool)
        n_fail = model_fail.sum()
        if n_fail == 0:
            continue
        acc_vals.append(df_sorted.iloc[i]["acc"])
        frac_hard.append((model_fail & hard_q).sum() / n_fail)
        frac_med.append((model_fail & medium_q).sum() / n_fail)
        frac_easy.append((model_fail & easy_q).sum() / n_fail)

    acc_vals = np.array(acc_vals)
    frac_hard = np.array(frac_hard)
    frac_med = np.array(frac_med)
    frac_easy = np.array(frac_easy)

    # ── 4. Bimodality test ────────────────────────────────────────────────────
    # Hartigan's dip test proxy: compare std of failure rate to
    # mixture-of-two-Bernoullis best fit
    fr = fail_rate_top
    observed_bimod = fr.std()

    # Under unimodal (single Bernoulli with same mean), variance = p(1-p)/1
    p_mean = fr.mean()
    expected_std_unimodal = np.sqrt(p_mean * (1 - p_mean))

    # Bimodality coefficient (BC): BC > 0.555 suggests bimodality
    n = len(fr)
    sk = stats.skew(fr)
    kurt = stats.kurtosis(fr)  # excess kurtosis
    bc = (sk**2 + 1) / (kurt + 3 * (n - 1)**2 / ((n - 2) * (n - 3)))
    print(f"\n  Question failure rate distribution (among top-{TOP_K}):")
    print(f"    Mean failure rate:    {p_mean:.3f}")
    print(f"    Std:                  {observed_bimod:.3f}")
    print(f"    Skewness:             {sk:.3f}")
    print(f"    Excess kurtosis:      {kurt:.3f}")
    print(f"    Bimodality coeff BC:  {bc:.3f}  (>0.555 = bimodal)")

    # ── 5. Stability of hard-question cluster across model families ───────────
    # Group top-K models by family (rough heuristic: first part of model name)
    families = {}
    for idx, row in top.iterrows():
        fam = row["model"].split("__")[0] if "__" in row["model"] else row["model"].split("-")[0]
        families.setdefault(fam, []).append(idx)

    print(f"\n  Model families in top-{TOP_K}:")
    for fam, idxs in sorted(families.items(), key=lambda x: -len(x[1])):
        print(f"    {fam}: {len(idxs)} models")

    # For each pair of families, compute overlap of hard questions
    # (questions that ≥50% of each family's members fail)
    family_hard = {}
    for fam, idxs in families.items():
        if len(idxs) < 2:
            continue
        rows = [df_sorted.loc[i, q_cols].values for i in idxs]
        fm = 1 - np.vstack(rows)  # fail matrix for this family
        family_hard[fam] = (fm.mean(axis=0) >= 0.5)

    fam_names = list(family_hard.keys())
    if len(fam_names) >= 2:
        print(f"\n  Cross-family hard-question Jaccard:")
        for i, fa in enumerate(fam_names):
            for j, fb in enumerate(fam_names):
                if j <= i:
                    continue
                a = family_hard[fa]
                b = family_hard[fb]
                inter = (a & b).sum()
                union = (a | b).sum()
                j_score = inter / union if union > 0 else 0
                print(f"    {fa} ∩ {fb}: {j_score:.3f}  ({inter} shared hard questions)")

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"Saturation Deep Dive — {ds_name}  (top-{TOP_K} models)", fontsize=13)

    # A: Failure rate distribution (all models)
    ax = axes[0, 0]
    ax.hist(fail_rate_all, bins=60, color="grey", alpha=0.7, label="All models")
    ax.hist(fail_rate_top, bins=60, color="steelblue", alpha=0.7, label=f"Top-{TOP_K}")
    ax.axvline(HARD_THRESHOLD, color="red", linestyle="--", linewidth=1.3, label=f"hard threshold {HARD_THRESHOLD:.0%}")
    ax.axvline(EASY_THRESHOLD, color="green", linestyle="--", linewidth=1.3, label=f"easy threshold {EASY_THRESHOLD:.0%}")
    ax.set_xlabel("Question failure rate", fontsize=9)
    ax.set_ylabel("# questions", fontsize=9)
    ax.set_title("(A) Distribution of question difficulty", fontsize=9)
    ax.legend(fontsize=7)

    # B: CDF of question failure rates — bimodality visible
    ax = axes[0, 1]
    fr_sorted = np.sort(fail_rate_top)
    ax.plot(fr_sorted, np.linspace(0, 1, len(fr_sorted)), color="steelblue", linewidth=1.5, label=f"Top-{TOP_K} observed")
    # Theoretical: uniform
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Uniform")
    # Single Bernoulli
    p = fail_rate_top.mean()
    x_bern = np.array([0, p - 1e-9, p, 1])
    y_bern = np.array([0, 0, 1, 1])
    ax.plot(x_bern, y_bern, "g:", linewidth=1.5, label=f"Point mass at {p:.2f}")
    ax.set_xlabel("Question failure rate (among top models)", fontsize=9)
    ax.set_ylabel("CDF", fontsize=9)
    ax.set_title("(B) CDF of question difficulty\n(S-curve = bimodal)", fontsize=9)
    ax.legend(fontsize=7)

    # C: Stacked bar — as model improves, which failure type shrinks?
    ax = axes[0, 2]
    rank = np.arange(len(acc_vals))
    ax.stackplot(acc_vals[::-1], frac_easy[::-1], frac_med[::-1], frac_hard[::-1],
                 labels=["Easy (unique wins)", "Medium", "Hard (stuck)"],
                 colors=["#4CAF50", "#FF9800", "#F44336"], alpha=0.85)
    ax.set_xlabel("Model accuracy (rank 1=best on right)", fontsize=9)
    ax.set_ylabel("Fraction of failures", fontsize=9)
    ax.set_title("(C) Failure decomposition by rank\n(where do improvements come from?)", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")

    # D: Absolute counts instead of fractions
    ax = axes[1, 0]
    n_hard_abs = np.array([(1 - df_sorted.iloc[i][q_cols].values).astype(bool) for i in range(len(acc_vals))])
    n_hard_per_model = np.array([(1 - df_sorted.iloc[i][q_cols].values).astype(bool) for i in range(len(acc_vals))])
    hard_abs = np.array([((1 - df_sorted.iloc[i][q_cols].values).astype(bool) & hard_q).sum() for i in range(len(acc_vals))])
    med_abs = np.array([((1 - df_sorted.iloc[i][q_cols].values).astype(bool) & medium_q).sum() for i in range(len(acc_vals))])
    easy_abs = np.array([((1 - df_sorted.iloc[i][q_cols].values).astype(bool) & easy_q).sum() for i in range(len(acc_vals))])
    total_fail = hard_abs + med_abs + easy_abs

    ax.plot(acc_vals, hard_abs, "r-o", markersize=4, linewidth=1.3, label=f"Hard (≥{HARD_THRESHOLD:.0%})")
    ax.plot(acc_vals, med_abs, "orange", marker="s", markersize=4, linewidth=1.3, label="Medium")
    ax.plot(acc_vals, easy_abs, "g-^", markersize=4, linewidth=1.3, label="Easy (≤20%)")
    ax.set_xlabel("Model accuracy", fontsize=9)
    ax.set_ylabel("# failures", fontsize=9)
    ax.set_title("(D) Failure counts by type vs accuracy", fontsize=9)
    ax.legend(fontsize=7)
    ax.invert_xaxis()

    # E: The hard-question cluster — failure rate correlation between top-2 models
    ax = axes[1, 1]
    if len(top) >= 2:
        m1_fail = (1 - top.iloc[0][q_cols].values).astype(float)
        m2_fail = (1 - top.iloc[1][q_cols].values).astype(float)
        # Scatter with jitter
        jitter = 0.03
        rng = np.random.default_rng(0)
        jx = rng.uniform(-jitter, jitter, len(m1_fail))
        jy = rng.uniform(-jitter, jitter, len(m2_fail))
        colors = np.where(hard_q, "red", np.where(easy_q, "green", "orange"))
        ax.scatter(m1_fail + jx, m2_fail + jy, c=colors, alpha=0.15, s=2)
        # Legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=6, label='Hard'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', markersize=6, label='Medium'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=6, label='Easy'),
        ]
        ax.legend(handles=legend_elements, fontsize=7)
        agreement = ((m1_fail > 0.5) == (m2_fail > 0.5)).mean()
        ax.set_xlabel(f"Rank 1 model failure ({top.iloc[0]['model'].split('__')[-1][:20]})", fontsize=7)
        ax.set_ylabel(f"Rank 2 model failure ({top.iloc[1]['model'].split('__')[-1][:20]})", fontsize=7)
        ax.set_title(f"(E) Failure agreement: top-2 models\n(agreement={agreement:.1%})", fontsize=9)

    # F: How much of the performance gap between rank 1 and rank K
    #    is captured by medium questions (not hard, not easy)?
    ax = axes[1, 2]
    best_acc = acc_vals[0]
    rank_accs = acc_vals
    gap = best_acc - rank_accs  # positive for lower-ranked models

    gap_from_hard = (hard_abs[0] - hard_abs) / N_total  # hard questions solved by rank 1 but not rank i
    gap_from_med = (med_abs[0] - med_abs) / N_total
    gap_from_easy = (easy_abs[0] - easy_abs) / N_total

    ax.scatter(gap, gap_from_hard, alpha=0.7, s=20, c="red", label="Hard questions")
    ax.scatter(gap, gap_from_med, alpha=0.7, s=20, c="orange", label="Medium questions")
    ax.scatter(gap, gap_from_easy, alpha=0.7, s=20, c="green", label="Easy questions")
    ax.plot([0, gap.max()], [0, gap.max()], "k--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Overall accuracy gap from rank-1", fontsize=9)
    ax.set_ylabel("Gap attributable to question type", fontsize=9)
    ax.set_title("(F) What drives the gap vs rank-1?\n(orange medium = room for improvement)", fontsize=9)
    ax.legend(fontsize=7)

    plt.tight_layout()
    fname = f"saturation_deep_dive_{ds_name.replace('+','_plus_')}"
    plt.savefig(OUT_DIR / f"{fname}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\n  → Saved: {fname}.png")

    return {
        "ds_name": ds_name,
        "n_questions": N_total,
        "n_hard": int(hard_q.sum()),
        "pct_hard": float(hard_q.mean()),
        "n_easy": int(easy_q.sum()),
        "pct_easy": float(easy_q.mean()),
        "bimodality_coeff": float(bc),
        "fail_rate_top_mean": float(p_mean),
        "fail_rate_top_std": float(observed_bimod),
    }


if __name__ == "__main__":
    all_results = []
    for ds_name, path in DATASETS.items():
        print(f"Loading {ds_name}...")
        df, q_cols = load_data(path)
        res = analyze(ds_name, df, q_cols)
        all_results.append(res)

    print("\n\nFINAL SUMMARY")
    print("="*60)
    for r in all_results:
        print(f"\n{r['ds_name']}:")
        print(f"  Total questions:          {r['n_questions']}")
        print(f"  Hard questions (≥80%):    {r['n_hard']}  ({r['pct_hard']:.1%})")
        print(f"  Easy questions (≤20%):    {r['n_easy']}  ({r['pct_easy']:.1%})")
        print(f"  Bimodality coefficient:   {r['bimodality_coeff']:.3f}  (>0.555 bimodal)")
        print(f"  Mean failure rate (top):  {r['fail_rate_top_mean']:.3f}")
