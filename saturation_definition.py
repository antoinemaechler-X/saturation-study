"""
Formal saturation analysis based on the definition:

    If F_K (failures of the latest model iteration K) ≈ ⋂ᵢ Fᵢ (intersection of all failure
    sets across iterations), then we call this saturation.

The intuition: a saturated model can no longer reduce its failure set — every question
it fails is one that ALL previous iterations also failed. There are no "easy wins" left.

We implement:
  1. Saturation score  S_K = |F_K ∩ Core_{1..K}| / |F_K ∪ Core_{1..K}|   (Jaccard)
     Alternative:      P_K = |F_K ∩ Core_{1..K}| / |F_K|                  (precision)
                       R_K = |F_K ∩ Core_{1..K}| / |Core_{1..K}|          (recall)

  2. A formal statistical test:
     H0 : model fails questions uniformly at random (not saturated)
     H1 : failures concentrate on the Core   (saturated)
     Test: |F_K ∩ Core| ~ Hypergeometric(N, |Core|, |F_K|) under H0
     p-value = P(X ≥ observed)

  3. Saturation trajectory: how do S_k evolve across iterations?

  4. Benchmark-level saturation: how does the community-wide Core shrink as better
     models appear?

  5. Saturation horizon: fit a trend and estimate when S → 1.

  6. Cross-family core sharing: do independently developed model families share the same
     "irreducible" core?
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.stats import hypergeom
from pathlib import Path

DATA_DIR = Path("data/processed")
OUT_DIR = Path(".")

DATASETS = {
    "mmlu-pro": DATA_DIR / "mmlu-pro" / "M1.csv",
    "bbh+": DATA_DIR / "bbh+gpqa+ifeval+math+musr" / "M1.csv",
}
META_COLS = ["model", "created_date", "sha"]


# ════════════════════════════════════════════════════════════════════════════
# Core utilities
# ════════════════════════════════════════════════════════════════════════════

def load_data(path):
    df = pd.read_csv(path)
    q_cols = [c for c in df.columns if c not in META_COLS]
    df["acc"] = df[q_cols].mean(axis=1)
    df["created_date"] = pd.to_datetime(df["created_date"], utc=True)
    return df, q_cols


def get_failure_set(row, q_cols):
    """Return boolean array: True where model fails."""
    return (row[q_cols].values == 0).astype(bool)


def cumulative_core(fail_vectors):
    """⋂ᵢ Fᵢ over a list of boolean failure arrays (ordered by iteration)."""
    core = fail_vectors[0].copy()
    for fv in fail_vectors[1:]:
        core &= fv
    return core


def saturation_scores(F_k, core):
    """
    Compute Jaccard, precision, recall of F_k vs core.
    Also excess precision = precision - |core|/N (baseline under independence).
    """
    N = len(F_k)
    inter = (F_k & core).sum()
    union = (F_k | core).sum()
    n_Fk = F_k.sum()
    n_core = core.sum()

    jaccard = inter / union if union > 0 else 0.0
    precision = inter / n_Fk if n_Fk > 0 else 0.0   # P(in core | model fails)
    recall = inter / n_core if n_core > 0 else 0.0    # P(model fails | in core)
    baseline_precision = n_core / N                    # random baseline
    excess_precision = precision - baseline_precision

    return {
        "jaccard": jaccard,
        "precision": precision,
        "recall": recall,
        "excess_precision": excess_precision,
        "n_Fk": int(n_Fk),
        "n_core": int(n_core),
        "n_inter": int(inter),
        "N": N,
    }


def hypergeometric_test(N, n_core, n_Fk, n_inter):
    """
    Test H0: failures are drawn uniformly without replacement from N questions.
    Under H0: n_inter ~ Hypergeom(N, n_core, n_Fk).
    Returns one-sided p-value P(X ≥ n_inter).
    """
    # Hypergeom: population N, successes in population n_core, draws n_Fk
    dist = hypergeom(N, n_core, n_Fk)
    p_value = 1 - dist.cdf(n_inter - 1)   # P(X >= n_inter)
    expected = dist.mean()
    std = dist.std()
    z = (n_inter - expected) / std if std > 0 else np.inf
    return {"p_value": p_value, "expected_null": expected, "z_score": z}


# ════════════════════════════════════════════════════════════════════════════
# Family extraction
# ════════════════════════════════════════════════════════════════════════════

# Manually curated families for clarity (name → list of model names in order)
FAMILIES = {
    "calme-rys-78B": [
        "MaziyarPanahi__calme-2.1-rys-78b",
        "MaziyarPanahi__calme-2.2-rys-78b",
        "MaziyarPanahi__calme-2.3-rys-78b",
        "MaziyarPanahi__calme-2.4-rys-78b",
        "MaziyarPanahi__calme-3.1-instruct-78b",
        "MaziyarPanahi__calme-3.2-instruct-78b",
    ],
    "calme-qwen2.5-72B": [
        "MaziyarPanahi__calme-2.1-qwen2.5-72b",
        "MaziyarPanahi__calme-2.2-qwen2.5-72b",
    ],
    "calme-qwen2-72B": [
        "MaziyarPanahi__calme-2.1-qwen2-72b",
        "MaziyarPanahi__calme-2.2-qwen2-72b",
        "MaziyarPanahi__calme-2.3-qwen2-72b",
    ],
    "calme-llama3.1-70B": [
        "MaziyarPanahi__calme-2.1-llama3.1-70b",
        "MaziyarPanahi__calme-2.2-llama3.1-70b",
        "MaziyarPanahi__calme-2.3-llama3.1-70b",
    ],
    "rombos-qwen-scale": [
        "rombodawg__Rombos-LLM-V2.5-Qwen-3b",
        "rombodawg__Rombos-LLM-V2.5-Qwen-7b",
        "rombodawg__Rombos-LLM-V2.5-Qwen-14b",
        "rombodawg__Rombos-LLM-V2.5-Qwen-32b",
        "rombodawg__Rombos-LLM-V2.5-Qwen-72b",
    ],
    "jeffmeloy-nerd": [
        "jeffmeloy__Qwen2.5-7B-nerd-uncensored-v1.1",
        "jeffmeloy__Qwen2.5-7B-nerd-uncensored-v1.2",
        "jeffmeloy__Qwen2.5-7B-nerd-uncensored-v1.3",
        "jeffmeloy__Qwen2.5-7B-nerd-uncensored-v1.4",
        "jeffmeloy__Qwen2.5-7B-nerd-uncensored-v1.5",
    ],
    "ZEUS-8B": [
        "T145__ZEUS-8B-V2",
        "T145__ZEUS-8B-V3",
        "T145__ZEUS-8B-V4",
        "T145__ZEUS-8B-V6",
        "T145__ZEUS-8B-V7",
        "T145__ZEUS-8B-V8",
    ],
    "Qwen-scale": [
        "Qwen__Qwen2.5-3B",
        "Qwen__Qwen2.5-7B",
        "Qwen__Qwen2.5-14B",
        "Qwen__Qwen2.5-32B",
        "Qwen__Qwen2.5-72B",
    ],
}


def extract_family(df, q_cols, model_names):
    """Extract ordered rows for a model family (in given order)."""
    rows = []
    for name in model_names:
        row = df[df["model"] == name]
        if len(row) == 0:
            print(f"  WARNING: model not found: {name}")
            continue
        rows.append(row.iloc[0])
    return rows


# ════════════════════════════════════════════════════════════════════════════
# Saturation trajectory for one family
# ════════════════════════════════════════════════════════════════════════════

def compute_saturation_trajectory(rows, q_cols):
    """
    For a family of K iterations, compute:
    - Core_k = ⋂ F_1..F_k  for k = 1..K
    - S_k using F_K (latest) vs Core_{1..k}  (how much does latest match growing core)
    - Also S_k using F_k vs Core_{1..k}  (saturation of each generation itself)
    Returns a DataFrame with one row per iteration.
    """
    fail_vecs = [get_failure_set(r, q_cols) for r in rows]
    names = [r["model"].split("__")[-1] for r in rows]
    accs = [r["acc"] for r in rows]
    N = len(q_cols)

    records = []
    cumcore = fail_vecs[0].copy()

    for k, (fv, name, acc) in enumerate(zip(fail_vecs, names, accs)):
        if k > 0:
            cumcore = cumcore & fv

        # Saturation of this generation vs core through THIS generation
        sc = saturation_scores(fv, cumcore)
        test = hypergeometric_test(N, sc["n_core"], sc["n_Fk"], sc["n_inter"])

        records.append({
            "iteration": k + 1,
            "name": name,
            "acc": acc,
            "n_Fk": sc["n_Fk"],
            "n_core": int(cumcore.sum()),
            "n_inter": sc["n_inter"],
            "jaccard": sc["jaccard"],
            "precision": sc["precision"],
            "recall": sc["recall"],
            "excess_precision": sc["excess_precision"],
            "baseline_precision": sc["baseline_precision"] if "baseline_precision" in sc else cumcore.sum() / N,
            "p_value": test["p_value"],
            "z_score": test["z_score"],
            "expected_null_inter": test["expected_null"],
        })

    return pd.DataFrame(records), fail_vecs


def compute_forward_saturation(fail_vecs, q_cols, names, accs):
    """
    For each iteration k, compute Jaccard(F_k, Core_{1..K})
    where Core_{1..K} is the final core (all iterations).
    Shows how early models relate to the final hard core.
    """
    N = len(q_cols)
    final_core = fail_vecs[0].copy()
    for fv in fail_vecs[1:]:
        final_core &= fv

    records = []
    for k, (fv, name, acc) in enumerate(zip(fail_vecs, names, accs)):
        sc = saturation_scores(fv, final_core)
        records.append({
            "iteration": k + 1,
            "name": name,
            "acc": acc,
            "precision_vs_final_core": sc["precision"],
            "recall_vs_final_core": sc["recall"],
            "jaccard_vs_final_core": sc["jaccard"],
        })
    return pd.DataFrame(records), final_core


# ════════════════════════════════════════════════════════════════════════════
# Benchmark-level saturation: community-wide Core across top-K models
# ════════════════════════════════════════════════════════════════════════════

def benchmark_saturation_curve(df, q_cols, n_top=100):
    """
    Sort all models by accuracy descending.
    Compute Core_{top-k} for k = 1..n_top.
    Track: |Core_k|, and saturation of best model vs Core_k.
    """
    df_sorted = df.sort_values("acc", ascending=False).reset_index(drop=True)
    N = len(q_cols)

    fail_best = get_failure_set(df_sorted.iloc[0], q_cols)
    core = get_failure_set(df_sorted.iloc[0], q_cols)

    records = []
    for k in range(n_top):
        row = df_sorted.iloc[k]
        fv = get_failure_set(row, q_cols)
        if k > 0:
            core = core & fv

        sc = saturation_scores(fail_best, core)
        test = hypergeometric_test(N, sc["n_core"], sc["n_Fk"], sc["n_inter"])

        records.append({
            "rank": k + 1,
            "model": row["model"],
            "acc": row["acc"],
            "n_core": int(core.sum()),
            "pct_core": core.sum() / N,
            "jaccard_best_vs_core": sc["jaccard"],
            "precision_best_vs_core": sc["precision"],
            "recall_best_vs_core": sc["recall"],
            "z_score": test["z_score"],
            "p_value": test["p_value"],
        })

    return pd.DataFrame(records)


# ════════════════════════════════════════════════════════════════════════════
# Cross-family core sharing
# ════════════════════════════════════════════════════════════════════════════

def cross_family_core_sharing(df, q_cols, families_subset=None):
    """
    Compute the final core for each family, then pairwise Jaccard between cores.
    """
    if families_subset is None:
        families_subset = FAMILIES

    family_cores = {}
    family_accs = {}

    for fname, model_names in families_subset.items():
        rows = extract_family(df, q_cols, model_names)
        if len(rows) < 2:
            continue
        fail_vecs = [get_failure_set(r, q_cols) for r in rows]
        core = cumulative_core(fail_vecs)
        family_cores[fname] = core
        family_accs[fname] = max(r["acc"] for r in rows)

    names = list(family_cores.keys())
    K = len(names)
    jaccard_mat = np.zeros((K, K))
    for i, fn1 in enumerate(names):
        for j, fn2 in enumerate(names):
            a = family_cores[fn1]
            b = family_cores[fn2]
            inter = (a & b).sum()
            union = (a | b).sum()
            jaccard_mat[i, j] = inter / union if union > 0 else 0.0

    return names, family_cores, family_accs, jaccard_mat


# ════════════════════════════════════════════════════════════════════════════
# Saturation horizon: extrapolation
# ════════════════════════════════════════════════════════════════════════════

def fit_saturation_horizon(traj_df, metric="precision"):
    """
    Fit a simple saturating curve  S(k) = 1 - exp(-λ * k)  or linear
    to the precision vs iteration, and estimate when S → 0.95.
    Also fit vs accuracy.
    """
    k = traj_df["iteration"].values.astype(float)
    S = traj_df[metric].values

    # Fit  S(k) = a - b * exp(-c * k)
    from scipy.optimize import curve_fit

    def sat_curve(x, a, b, c):
        return a - b * np.exp(-c * x)

    try:
        popt, pcov = curve_fit(sat_curve, k, S, p0=[1.0, 1.0, 0.5], maxfev=5000,
                               bounds=([0, 0, 0], [2, 2, 10]))
        a, b, c = popt
        # When does S = 0.95? → 0.95 = a - b*exp(-c*k)  → k = -log((a-0.95)/b)/c
        if a > 0.95 and b > 0:
            k_95 = -np.log((a - 0.95) / b) / c
        else:
            k_95 = np.inf
        return popt, k_95, sat_curve
    except Exception:
        return None, np.inf, None


# ════════════════════════════════════════════════════════════════════════════
# Main plotting
# ════════════════════════════════════════════════════════════════════════════

def shorten(name, n=22):
    return name[:n]


def plot_family_saturation(ds_name, df, q_cols, out_dir):
    """Main multi-panel figure for one dataset."""
    N = len(q_cols)
    available_families = {}
    for fname, model_names in FAMILIES.items():
        rows = extract_family(df, q_cols, model_names)
        if len(rows) >= 3:
            available_families[fname] = (rows, model_names[:len(rows)])

    print(f"\n{'='*65}")
    print(f"Dataset: {ds_name}   N={N} questions")
    print(f"Available families: {list(available_families.keys())}")
    print(f"{'='*65}")

    # ── Figure 1: Saturation trajectories for all families ──────────────────
    nfam = len(available_families)
    fig, axes = plt.subplots(2, max(nfam, 1), figsize=(4 * nfam, 8), squeeze=False)
    fig.suptitle(f"Saturation Trajectories — {ds_name}", fontsize=13, y=1.01)

    traj_results = {}
    for col, (fname, (rows, mnames)) in enumerate(available_families.items()):
        traj_df, fail_vecs = compute_saturation_trajectory(rows, q_cols)
        names = [r["model"].split("__")[-1] for r in rows]
        accs = [r["acc"] for r in rows]

        fwd_df, final_core = compute_forward_saturation(fail_vecs, q_cols, names, accs)
        traj_results[fname] = (traj_df, fwd_df, final_core)

        # Top row: saturation score vs iteration
        ax = axes[0, col]
        iters = traj_df["iteration"]
        ax.plot(iters, traj_df["precision"], "o-", color="steelblue", lw=1.8, ms=6, label="precision  P(in core | fail)")
        ax.plot(iters, traj_df["recall"], "s--", color="darkorange", lw=1.8, ms=6, label="recall  P(fail | in core)")
        ax.plot(iters, traj_df["jaccard"], "^:", color="purple", lw=1.8, ms=6, label="Jaccard")
        ax.plot(iters, traj_df["baseline_precision"], "k--", lw=1, alpha=0.5, label="baseline (random)")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Iteration", fontsize=9)
        ax.set_ylabel("Saturation score", fontsize=9)
        ax.set_title(f"{fname}\nacc: {accs[0]:.3f}→{accs[-1]:.3f}", fontsize=8)
        ax.legend(fontsize=6, loc="lower right")
        # Mark each model name
        for i, (it, nm) in enumerate(zip(iters, names)):
            ax.annotate(nm[:18], (it, traj_df["precision"].iloc[i]),
                        fontsize=5, rotation=45, ha="left", xytext=(3, 3), textcoords="offset points")

        # Add significance markers
        for _, r in traj_df.iterrows():
            if r["p_value"] < 0.001:
                ax.annotate("***", (r["iteration"], r["precision"] + 0.03), fontsize=8, ha="center", color="red")
            elif r["p_value"] < 0.01:
                ax.annotate("**", (r["iteration"], r["precision"] + 0.03), fontsize=8, ha="center", color="darkorange")

        print(f"\n  Family: {fname}")
        print(traj_df[["iteration", "name", "acc", "n_Fk", "n_core",
                        "precision", "recall", "jaccard",
                        "excess_precision", "p_value", "z_score"]].to_string(index=False))

        # Bottom row: Core size vs iteration
        ax2 = axes[1, col]
        ax2_r = ax2.twinx()
        ax2.bar(iters, traj_df["n_core"] / N * 100, color="salmon", alpha=0.7, label="% Core size")
        ax2.bar(iters, traj_df["n_Fk"] / N * 100, width=0.4, color="steelblue", alpha=0.4, label="% F_k size")
        ax2_r.plot(iters, traj_df["z_score"], "ko-", ms=4, linewidth=1.5, label="z-score (sat. test)")
        ax2_r.axhline(1.96, color="red", linestyle="--", linewidth=0.9, alpha=0.7)
        ax2.set_xlabel("Iteration", fontsize=9)
        ax2.set_ylabel("% of questions", fontsize=9)
        ax2_r.set_ylabel("z-score", fontsize=9, color="black")
        ax2.set_title("Core shrinkage + test z-score", fontsize=8)
        ax2.legend(fontsize=6, loc="upper right")
        ax2_r.legend(fontsize=6, loc="lower right")

    plt.tight_layout()
    fname_out = f"sat_trajectories_{ds_name.replace('+','plus')}"
    plt.savefig(out_dir / f"{fname_out}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\n  → Saved {fname_out}.png")

    return traj_results, available_families


def plot_benchmark_saturation(ds_name, df, q_cols, out_dir, n_top=80):
    """
    Community-wide saturation: as we add more top models to the Core,
    how does the best model's saturation score evolve?
    """
    print(f"\n  Computing benchmark saturation curve (top-{n_top})...")
    bench_df = benchmark_saturation_curve(df, q_cols, n_top=n_top)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Benchmark-Level Saturation — {ds_name}", fontsize=12)

    # A: Core size shrinkage
    ax = axes[0]
    ax.plot(bench_df["rank"], bench_df["pct_core"] * 100, "steelblue", lw=1.8, marker=".", ms=3)
    ax.set_xlabel("# models included in Core (best → worst)", fontsize=9)
    ax.set_ylabel("Core size (% of questions)", fontsize=9)
    ax.set_title("(A) Core shrinkage as more top models added", fontsize=9)
    ax.fill_between(bench_df["rank"], bench_df["pct_core"] * 100, alpha=0.2, color="steelblue")
    ax2 = ax.twinx()
    ax2.plot(bench_df["rank"], bench_df["acc"], "r-", lw=1.2, alpha=0.6)
    ax2.set_ylabel("Model accuracy at rank k", fontsize=8, color="red")

    # B: Best model's saturation score vs community core
    ax = axes[1]
    ax.plot(bench_df["rank"], bench_df["precision_best_vs_core"], "o-", color="steelblue",
            ms=3, lw=1.5, label="precision (P(in core | best fails))")
    ax.plot(bench_df["rank"], bench_df["recall_best_vs_core"], "s--", color="darkorange",
            ms=3, lw=1.5, label="recall (P(best fails | in core))")
    ax.plot(bench_df["rank"], bench_df["jaccard_best_vs_core"], "^:", color="purple",
            ms=3, lw=1.5, label="Jaccard")
    ax.set_xlabel("# models in community Core", fontsize=9)
    ax.set_ylabel("Saturation score", fontsize=9)
    ax.set_title("(B) Best model's saturation score\nvs expanding community Core", fontsize=9)
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.9, color="gray", linestyle=":", lw=1, alpha=0.8, label="0.9 threshold")

    # C: z-score of statistical test
    ax = axes[2]
    ax.plot(bench_df["rank"], bench_df["z_score"], "k-", lw=1.5, marker=".", ms=3)
    ax.axhline(1.96, color="red", linestyle="--", lw=1.2, label="p=0.05 (z=1.96)")
    ax.axhline(3.09, color="darkred", linestyle="--", lw=1.2, label="p=0.001 (z=3.09)")
    ax.set_xlabel("# models in community Core", fontsize=9)
    ax.set_ylabel("z-score (saturation test)", fontsize=9)
    ax.set_title("(C) Statistical significance of saturation\n(is best model's failure set = core?)", fontsize=9)
    ax.legend(fontsize=7)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    fname_out = f"sat_benchmark_{ds_name.replace('+','plus')}"
    plt.savefig(out_dir / f"{fname_out}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  → Saved {fname_out}.png")
    return bench_df


def plot_cross_family(ds_name, df, q_cols, available_families, traj_results, out_dir):
    """Cross-family core sharing + visualize what's in the cores."""
    # Build cores for available families only
    fam_subset = {k: FAMILIES[k] for k in available_families if k in FAMILIES}
    names, family_cores, family_accs, jaccard_mat = cross_family_core_sharing(df, q_cols, fam_subset)

    if len(names) < 2:
        print("  Not enough families for cross-family analysis.")
        return

    N = len(q_cols)
    # All-questions failure rate (all models)
    df_sorted = df.sort_values("acc", ascending=False)
    all_fail_rate = (1 - df_sorted[q_cols].values[:50]).mean(axis=0)  # top-50 models

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 3, hspace=0.45, wspace=0.38, figure=fig)
    fig.suptitle(f"Cross-Family Core Sharing — {ds_name}", fontsize=13)

    # A: Jaccard heatmap between family cores
    ax_a = fig.add_subplot(gs[0, 0])
    im = ax_a.imshow(jaccard_mat, cmap="YlOrRd", vmin=0, vmax=1)
    ax_a.set_xticks(range(len(names)))
    ax_a.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax_a.set_yticks(range(len(names)))
    ax_a.set_yticklabels(names, fontsize=7)
    plt.colorbar(im, ax=ax_a, shrink=0.8)
    ax_a.set_title("(A) Jaccard between family Cores", fontsize=9)
    for i in range(len(names)):
        for j in range(len(names)):
            ax_a.text(j, i, f"{jaccard_mat[i,j]:.2f}", ha="center", va="center",
                      fontsize=6, color="black" if jaccard_mat[i, j] < 0.7 else "white")

    # B: Core sizes
    ax_b = fig.add_subplot(gs[0, 1])
    core_sizes = [family_cores[n].sum() / N * 100 for n in names]
    max_accs = [family_accs[n] for n in names]
    bars = ax_b.barh(names, core_sizes, color="steelblue", alpha=0.8)
    ax_b.set_xlabel("Core size (% of questions)", fontsize=9)
    ax_b.set_title("(B) Family core sizes", fontsize=9)
    for bar, acc in zip(bars, max_accs):
        ax_b.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                  f"acc={acc:.2f}", va="center", fontsize=7)

    # C: Where do the cores sit in the question difficulty distribution?
    ax_c = fig.add_subplot(gs[0, 2])
    top50_fail_rate = (1 - df_sorted[q_cols].values[:50]).mean(axis=0)
    colors_fam = plt.cm.tab10(np.linspace(0, 0.7, len(names)))
    ax_c.hist(top50_fail_rate, bins=50, color="lightgray", density=True, alpha=0.7,
              label="All questions")
    for i, (fname, c) in enumerate(zip(names, colors_fam)):
        core_mask = family_cores[fname]
        if core_mask.sum() > 0:
            ax_c.hist(top50_fail_rate[core_mask], bins=30, density=True,
                      alpha=0.6, color=c, label=f"{fname} core")
    ax_c.set_xlabel("Question failure rate (top-50 models)", fontsize=9)
    ax_c.set_ylabel("Density", fontsize=9)
    ax_c.set_title("(C) Core questions live in hard tail", fontsize=9)
    ax_c.legend(fontsize=6)

    # D–F: Precision / recall / jaccard of F_k vs final core for main family
    main_fam = "calme-rys-78B" if "calme-rys-78B" in traj_results else list(traj_results.keys())[0]
    traj_df, fwd_df, final_core = traj_results[main_fam]

    ax_d = fig.add_subplot(gs[1, :])
    iters = traj_df["iteration"].values
    accs_plot = traj_df["acc"].values
    n_fk = traj_df["n_Fk"].values
    n_core = traj_df["n_core"].values
    n_inter = traj_df["n_inter"].values
    n_only_fk = n_fk - n_inter       # in F_k but NOT in Core (solvable)
    n_only_core = n_core - n_inter    # in Core but not F_k (model solved some core q?)
    n_neither = N - n_fk - n_only_core  # neither

    # Stacked breakdown
    x = np.arange(len(iters))
    width = 0.5
    bar1 = ax_d.bar(x, n_inter / N * 100, width, label="F_k ∩ Core (stuck hard)", color="#D32F2F")
    bar2 = ax_d.bar(x, n_only_fk / N * 100, width, bottom=n_inter / N * 100,
                    label="F_k \\ Core (solvable fails)", color="#FF8F00")
    bar3 = ax_d.bar(x, n_only_core / N * 100, width, bottom=(n_inter + n_only_fk) / N * 100,
                    label="Core \\ F_k (model solved core q?)", color="#7B1FA2", alpha=0.7)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels([f"v{it}\n{traj_df['name'].iloc[i][:16]}\nacc={accs_plot[i]:.3f}"
                          for i, it in enumerate(iters)], fontsize=7)
    ax_d.set_ylabel("% of all questions", fontsize=9)
    ax_d.set_title(f"(D) Failure decomposition across iterations — {main_fam}\n"
                   f"Red = stuck in core = saturated; Orange = still improvable; Purple = core partially solved",
                   fontsize=8)
    ax_d.legend(fontsize=7, loc="upper right")

    # G: Saturation score vs accuracy (across ALL top models for benchmark)
    ax_g = fig.add_subplot(gs[2, :2])
    df_top = df.sort_values("acc", ascending=False).head(200).reset_index(drop=True)
    final_community_core = get_failure_set(df_top.iloc[0], q_cols)
    for i in range(1, min(50, len(df_top))):
        final_community_core &= get_failure_set(df_top.iloc[i], q_cols)

    sat_scores = []
    for _, row in df_top.iterrows():
        fv = get_failure_set(row, q_cols)
        sc = saturation_scores(fv, final_community_core)
        sat_scores.append({
            "acc": row["acc"],
            "precision": sc["precision"],
            "recall": sc["recall"],
            "jaccard": sc["jaccard"],
        })
    sat_df = pd.DataFrame(sat_scores)

    ax_g.scatter(sat_df["acc"], sat_df["precision"], s=12, alpha=0.6, color="steelblue",
                 label="precision  P(in core | fail)")
    ax_g.scatter(sat_df["acc"], sat_df["recall"], s=12, alpha=0.6, color="darkorange",
                 label="recall  P(fail | in core)")
    ax_g.set_xlabel("Model accuracy", fontsize=9)
    ax_g.set_ylabel("Saturation score vs top-50 Community Core", fontsize=9)
    ax_g.set_title("(G) Saturation score vs accuracy\n(all top-200 models vs community core)", fontsize=9)
    ax_g.legend(fontsize=7)

    # H: Saturation test p-value distribution
    ax_h = fig.add_subplot(gs[2, 2])
    # For each model in top-200, test against community core
    p_values = []
    for _, row in df_top.iterrows():
        fv = get_failure_set(row, q_cols)
        sc = saturation_scores(fv, final_community_core)
        t = hypergeometric_test(N, sc["n_core"], sc["n_Fk"], sc["n_inter"])
        p_values.append(t["p_value"])
    p_values = np.array(p_values)
    ax_h.hist(np.log10(p_values + 1e-300), bins=40, color="steelblue", alpha=0.8, edgecolor="white")
    ax_h.axvline(np.log10(0.05), color="red", linestyle="--", lw=1.3, label="p=0.05")
    ax_h.axvline(np.log10(0.001), color="darkred", linestyle="--", lw=1.3, label="p=0.001")
    ax_h.set_xlabel("log₁₀(p-value) of saturation test", fontsize=9)
    ax_h.set_ylabel("# models", fontsize=9)
    ax_h.set_title("(H) P-value distribution:\nare top-200 models saturated?", fontsize=9)
    ax_h.legend(fontsize=7)
    pct_sig = (p_values < 0.05).mean() * 100
    ax_h.text(0.05, 0.95, f"{pct_sig:.0f}% models\np<0.05", transform=ax_h.transAxes,
              fontsize=8, va="top")

    plt.savefig(out_dir / f"sat_cross_family_{ds_name.replace('+','plus')}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  → Saved sat_cross_family_{ds_name}.png")


# ════════════════════════════════════════════════════════════════════════════
# Extra: saturation landscape — all pairs of consecutive accuracy bins
# ════════════════════════════════════════════════════════════════════════════

def saturation_landscape(ds_name, df, q_cols, out_dir):
    """
    For every model, compute its saturation score against the community Core built
    from the top-50 models. Plot as a function of accuracy + color by precision.
    Also: scatter of (|F_k|/N, |Core ∩ F_k|/|F_k|) to show saturation vs failure rate.
    """
    df_sorted = df.sort_values("acc", ascending=False).reset_index(drop=True)
    N = len(q_cols)

    # Community core from top-50
    core = get_failure_set(df_sorted.iloc[0], q_cols)
    for i in range(1, 50):
        core &= get_failure_set(df_sorted.iloc[i], q_cols)
    n_core = core.sum()

    print(f"\n  Community core (top-50): {n_core} questions ({n_core/N:.1%} of {N})")

    records = []
    for _, row in df_sorted.head(500).iterrows():
        fv = get_failure_set(row, q_cols)
        sc = saturation_scores(fv, core)
        t = hypergeometric_test(N, sc["n_core"], sc["n_Fk"], sc["n_inter"])
        records.append({
            "model": row["model"],
            "acc": row["acc"],
            "fail_rate": 1 - row["acc"],
            "precision": sc["precision"],
            "recall": sc["recall"],
            "jaccard": sc["jaccard"],
            "z_score": t["z_score"],
            "p_value": t["p_value"],
        })
    land_df = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Saturation Landscape — {ds_name}  (top-500 models)", fontsize=12)

    # A: precision vs accuracy
    ax = axes[0]
    sc = ax.scatter(land_df["acc"], land_df["precision"], c=land_df["z_score"],
                    cmap="plasma", s=15, alpha=0.7, vmin=0, vmax=50)
    plt.colorbar(sc, ax=ax, label="z-score (saturation test)")
    ax.set_xlabel("Model accuracy", fontsize=9)
    ax.set_ylabel("Saturation precision P(fail ∈ Core | model fails)", fontsize=9)
    ax.set_title("(A) More accurate models = more\nof their failures are in the Core", fontsize=9)
    ax.axhline(n_core / N, color="red", linestyle="--", lw=1, label=f"random baseline={n_core/N:.2f}")
    ax.legend(fontsize=7)

    # B: recall vs accuracy
    ax = axes[1]
    sc2 = ax.scatter(land_df["acc"], land_df["recall"], c=land_df["jaccard"],
                     cmap="YlOrRd", s=15, alpha=0.7, vmin=0, vmax=1)
    plt.colorbar(sc2, ax=ax, label="Jaccard")
    ax.set_xlabel("Model accuracy", fontsize=9)
    ax.set_ylabel("Saturation recall P(model fails | q in Core)", fontsize=9)
    ax.set_title("(B) Recall: does model fail most core questions?", fontsize=9)

    # C: fail_rate vs precision — the saturation "phase space"
    ax = axes[2]
    sc3 = ax.scatter(land_df["fail_rate"] * 100, land_df["precision"],
                     c=land_df["acc"], cmap="viridis", s=15, alpha=0.7)
    plt.colorbar(sc3, ax=ax, label="Model accuracy")
    ax.set_xlabel("Model failure rate (%)", fontsize=9)
    ax.set_ylabel("Saturation precision", fontsize=9)
    ax.set_title("(C) Saturation phase space:\nfailure rate vs. Core concentration", fontsize=9)
    # Theoretical boundary: if ALL fails are in core → precision = n_core / n_Fk * (n_core <= n_Fk)
    fr_range = np.linspace(n_core / N, 1, 200)
    ax.plot(fr_range * 100, n_core / N / fr_range, "r--", lw=1.5, label="perfect saturation (F_k = Core)")
    ax.axhline(n_core / N, color="gray", linestyle=":", lw=1, label=f"random baseline")
    ax.legend(fontsize=7)

    plt.tight_layout()
    fname_out = f"sat_landscape_{ds_name.replace('+','plus')}"
    plt.savefig(out_dir / f"{fname_out}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  → Saved {fname_out}.png")

    # Summary stats
    print(f"  Top-10 most saturated models (highest precision):")
    print(land_df.nlargest(10, "precision")[["model", "acc", "precision", "recall", "z_score"]].to_string(index=False))
    return land_df


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    for ds_name, path in DATASETS.items():
        print(f"\n{'#'*65}")
        print(f"# Dataset: {ds_name}")
        print(f"{'#'*65}")

        df, q_cols = load_data(path)

        # 1. Family saturation trajectories
        traj_results, available_families = plot_family_saturation(ds_name, df, q_cols, OUT_DIR)

        # 2. Benchmark-level saturation
        bench_df = plot_benchmark_saturation(ds_name, df, q_cols, OUT_DIR)

        # 3. Cross-family and main figure
        plot_cross_family(ds_name, df, q_cols, available_families, traj_results, OUT_DIR)

        # 4. Saturation landscape over all models
        land_df = saturation_landscape(ds_name, df, q_cols, OUT_DIR)
