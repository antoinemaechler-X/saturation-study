"""
Saturation Analysis: Do saturating LLMs fail on the same questions?

Hypothesis A (random noise): ~90% ceiling is due to stochastic errors — models
    fail on different random subsets of questions.
Hypothesis B (hard questions): top models consistently fail on the same subset
    of intrinsically hard questions — failure is structured, not random.

We test this by comparing:
1. Observed failure overlap (Jaccard) between top models
2. Expected overlap under independence (null: each model fails each question iid)
3. Per-question failure rate distribution among top-k models vs. expectation
4. Concentration of failures: how much of the "failure mass" sits on shared hard questions?
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── Config ──────────────────────────────────────────────────────────────────
DATA_DIR = Path("data/processed")
OUT_DIR = Path(".")
OUT_DIR.mkdir(exist_ok=True)

DATASETS = {
    "mmlu-pro": DATA_DIR / "mmlu-pro" / "M1.csv",
    "bbh+": DATA_DIR / "bbh+gpqa+ifeval+math+musr" / "M1.csv",
}

TOP_K = 20          # number of top ("saturating") models to examine
META_COLS = ["model", "created_date", "sha"]


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_data(path):
    df = pd.read_csv(path)
    q_cols = [c for c in df.columns if c not in META_COLS]
    df["acc"] = df[q_cols].mean(axis=1)
    return df, q_cols


def jaccard(a, b):
    """Jaccard similarity of failure sets."""
    union = (a | b).sum()
    if union == 0:
        return 0.0
    return (a & b).sum() / union


def expected_jaccard_independent(p_a, p_b):
    """Expected Jaccard under independent Bernoulli failures."""
    inter = p_a * p_b
    union = p_a + p_b - inter
    return inter / union if union > 0 else 0.0


def failure_overlap_stats(fail_mat):
    """
    fail_mat: (K, N) binary array, 1=fail.
    Returns:
        obs_jac   : (K,K) observed Jaccard matrix
        exp_jac   : (K,K) expected Jaccard under independence
        obs_lift  : obs / exp  (lift)
    """
    K, N = fail_mat.shape
    obs_jac = np.zeros((K, K))
    exp_jac = np.zeros((K, K))
    p = fail_mat.mean(axis=1)  # per-model failure rate

    for i in range(K):
        for j in range(i, K):
            a = fail_mat[i].astype(bool)
            b = fail_mat[j].astype(bool)
            obs_jac[i, j] = obs_jac[j, i] = jaccard(a, b)
            exp_jac[i, j] = exp_jac[j, i] = expected_jaccard_independent(p[i], p[j])

    lift = np.where(exp_jac > 0, obs_jac / exp_jac, np.nan)
    return obs_jac, exp_jac, lift


def question_failure_concentration(fail_mat, n_samples=500, rng=None):
    """
    For each question, count how many models (out of K) fail it.
    Compare to null distribution (shuffle per-model failures independently).
    Returns:
        top_fail_counts  : (N,) observed
        null_fail_counts : (n_samples, N) simulated under independence
    """
    if rng is None:
        rng = np.random.default_rng(42)

    K, N = fail_mat.shape
    top_fail_counts = fail_mat.sum(axis=0)  # (N,)

    # Null: permute each row independently (preserves per-model failure rate)
    null_counts = np.zeros((n_samples, N), dtype=np.float32)
    for s in range(n_samples):
        perm = fail_mat.copy().astype(float)
        for k in range(K):
            rng.shuffle(perm[k])
        null_counts[s] = perm.sum(axis=0)

    return top_fail_counts, null_counts


def unique_failure_analysis(fail_mat, model_names):
    """
    For each model, compute:
      - # questions only this model (among top-K) fails
      - # questions this model fails that are failed by ≥2 others (shared hard)
    """
    K, N = fail_mat.shape
    total_fail_per_q = fail_mat.sum(axis=0)  # (N,)

    records = []
    for i, name in enumerate(model_names):
        fi = fail_mat[i].astype(bool)
        n_total_fail = fi.sum()
        # "unique" = only this model fails among top-K
        n_unique = ((total_fail_per_q == 1) & fi).sum()
        # "shared" = at least 3 models (including this) fail it
        n_shared = ((total_fail_per_q >= 3) & fi).sum()
        records.append({
            "model": name,
            "n_fail": int(n_total_fail),
            "n_unique_fail": int(n_unique),
            "n_shared_fail": int(n_shared),
            "pct_unique": n_unique / n_total_fail if n_total_fail > 0 else np.nan,
            "pct_shared": n_shared / n_total_fail if n_total_fail > 0 else np.nan,
        })
    return pd.DataFrame(records)


# ── Plotting ─────────────────────────────────────────────────────────────────

def shorten(name, maxlen=25):
    name = name.split("__")[-1] if "__" in name else name
    return name[:maxlen]


def plot_dataset(ds_name, df, q_cols, top_k, out_dir):
    print(f"\n{'='*60}")
    print(f"Dataset: {ds_name}  |  {len(df)} models, {len(q_cols)} questions")
    print(f"{'='*60}")

    df_sorted = df.sort_values("acc", ascending=False).reset_index(drop=True)
    top = df_sorted.head(top_k)
    fail_mat = (1 - top[q_cols].values).astype(np.int8)  # (K, N)
    p_top = top["acc"].values  # accuracy of top-K models
    model_names = top["model"].values

    print(f"Top-{top_k} accuracy range: {p_top.min():.3f} – {p_top.max():.3f}")

    # 1. Failure overlap stats
    obs_jac, exp_jac, lift = failure_overlap_stats(fail_mat)

    # Off-diagonal values only
    mask = np.triu(np.ones((top_k, top_k), dtype=bool), k=1)
    obs_off = obs_jac[mask]
    exp_off = exp_jac[mask]
    lift_off = lift[mask]

    print(f"\nObs Jaccard  mean={obs_off.mean():.3f}  std={obs_off.std():.3f}")
    print(f"Exp Jaccard  mean={exp_off.mean():.3f}  std={exp_off.std():.3f}")
    print(f"Lift (obs/exp)  mean={np.nanmean(lift_off):.3f}  min={np.nanmin(lift_off):.3f}  max={np.nanmax(lift_off):.3f}")

    # 2. Per-question failure concentration
    print(f"\nComputing null distribution (500 permutations)...")
    top_fail_counts, null_counts = question_failure_concentration(fail_mat, n_samples=500)

    # Statistics
    null_mean = null_counts.mean(axis=0)
    null_std = null_counts.std(axis=0)

    # Fraction of questions each level of models agree on failing
    print(f"\nPer-question failure agreement (# of top-{top_k} models that fail it):")
    for k in [top_k, top_k-2, top_k//2, 3, 1, 0]:
        obs_n = (top_fail_counts == k).sum()
        null_n = (null_counts == k).mean(axis=0).sum()
        print(f"  {k:2d}/{top_k} agree: observed={obs_n:5d}  null_expected={null_n:7.1f}  ratio={obs_n/null_n if null_n>0 else np.inf:.2f}")

    # 3. Unique failure analysis
    uniq_df = unique_failure_analysis(fail_mat, model_names)
    print(f"\nUnique vs shared failures (top-{top_k} models):")
    print(uniq_df[["model", "n_fail", "n_unique_fail", "n_shared_fail", "pct_unique", "pct_shared"]].to_string(index=False))

    # ── Figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(f"Saturation Analysis — {ds_name}  (top-{top_k} models)", fontsize=14, y=0.98)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.40, wspace=0.35)

    # Panel A: Observed Jaccard heatmap
    ax_a = fig.add_subplot(gs[0, 0])
    short_names = [shorten(m) for m in model_names]
    im = ax_a.imshow(obs_jac, cmap="YlOrRd", vmin=0, vmax=1)
    ax_a.set_xticks(range(top_k))
    ax_a.set_xticklabels(short_names, rotation=90, fontsize=5)
    ax_a.set_yticks(range(top_k))
    ax_a.set_yticklabels(short_names, fontsize=5)
    plt.colorbar(im, ax=ax_a, shrink=0.8)
    ax_a.set_title("(A) Observed failure Jaccard", fontsize=9)

    # Panel B: Lift = obs/exp heatmap
    ax_b = fig.add_subplot(gs[0, 1])
    lift_plot = np.where(np.eye(top_k, dtype=bool), np.nan, lift)
    im2 = ax_b.imshow(lift_plot, cmap="RdBu_r", vmin=0.5, vmax=2.0)
    ax_b.set_xticks(range(top_k))
    ax_b.set_xticklabels(short_names, rotation=90, fontsize=5)
    ax_b.set_yticks(range(top_k))
    ax_b.set_yticklabels(short_names, fontsize=5)
    plt.colorbar(im2, ax=ax_b, shrink=0.8)
    ax_b.set_title("(B) Lift: obs/expected Jaccard", fontsize=9)
    # Add reference line annotation
    ax_b.text(0.5, -0.18, "1.0 = independent failures", transform=ax_b.transAxes,
              ha="center", fontsize=7, style="italic")

    # Panel C: Distribution of lifts (off-diagonal pairs)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.hist(lift_off, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    ax_c.axvline(1.0, color="red", linestyle="--", linewidth=1.5, label="independence (1.0)")
    ax_c.axvline(np.nanmean(lift_off), color="orange", linestyle="-", linewidth=1.5,
                 label=f"mean = {np.nanmean(lift_off):.2f}")
    ax_c.set_xlabel("Lift (obs Jaccard / expected)", fontsize=8)
    ax_c.set_ylabel("# model pairs", fontsize=8)
    ax_c.set_title("(C) Failure overlap lift distribution", fontsize=9)
    ax_c.legend(fontsize=7)

    # Panel D: Per-question failure count — observed vs null
    ax_d = fig.add_subplot(gs[1, :2])
    bins_d = np.arange(-0.5, top_k + 1.5, 1)
    obs_hist, _ = np.histogram(top_fail_counts, bins=bins_d)
    null_hist_mean = np.array([np.histogram(null_counts[s], bins=bins_d)[0]
                               for s in range(null_counts.shape[0])]).mean(axis=0)
    null_hist_std = np.array([np.histogram(null_counts[s], bins=bins_d)[0]
                              for s in range(null_counts.shape[0])]).std(axis=0)
    x = np.arange(top_k + 1)
    width = 0.35
    ax_d.bar(x - width/2, obs_hist, width, label="Observed (top models)", color="steelblue", alpha=0.85)
    ax_d.bar(x + width/2, null_hist_mean, width, label="Null (independent)", color="lightcoral", alpha=0.85,
             yerr=null_hist_std, capsize=2, error_kw={"linewidth": 0.8})
    ax_d.set_xlabel(f"# of top-{top_k} models failing the question", fontsize=9)
    ax_d.set_ylabel("# questions", fontsize=9)
    ax_d.set_title(f"(D) Distribution of question difficulty among top-{top_k} models", fontsize=9)
    ax_d.legend(fontsize=8)
    ax_d.set_yscale("log")

    # Panel E: Ratio obs/null per failure count level
    ax_e = fig.add_subplot(gs[1, 2])
    ratio = np.where(null_hist_mean > 0.1, obs_hist / null_hist_mean, np.nan)
    ax_e.plot(x, ratio, "o-", color="darkblue", linewidth=1.5, markersize=4)
    ax_e.axhline(1.0, color="red", linestyle="--", linewidth=1.2, label="independence")
    ax_e.set_xlabel(f"# top-{top_k} models failing", fontsize=9)
    ax_e.set_ylabel("obs / null ratio", fontsize=9)
    ax_e.set_title("(E) Failure concentration ratio\n(obs vs. independent null)", fontsize=9)
    ax_e.legend(fontsize=7)
    ax_e.set_ylim(0)

    # Panel F: Accuracy vs % unique failures
    ax_f = fig.add_subplot(gs[2, 0])
    ax_f.scatter(1 - p_top, uniq_df["pct_unique"], c=range(top_k), cmap="plasma",
                 s=60, zorder=3, edgecolors="k", linewidths=0.4)
    for i, name in enumerate(model_names):
        ax_f.annotate(shorten(name, 18), (1 - p_top[i], uniq_df["pct_unique"].iloc[i]),
                      fontsize=5, ha="left", va="bottom",
                      xytext=(3, 2), textcoords="offset points")
    ax_f.set_xlabel("Overall failure rate", fontsize=9)
    ax_f.set_ylabel("% failures that are unique\n(only this model fails)", fontsize=9)
    ax_f.set_title("(F) Unique vs total failures per model", fontsize=9)

    # Panel G: Accuracy vs % shared failures
    ax_g = fig.add_subplot(gs[2, 1])
    ax_g.scatter(1 - p_top, uniq_df["pct_shared"], c=range(top_k), cmap="plasma",
                 s=60, zorder=3, edgecolors="k", linewidths=0.4)
    for i, name in enumerate(model_names):
        ax_g.annotate(shorten(name, 18), (1 - p_top[i], uniq_df["pct_shared"].iloc[i]),
                      fontsize=5, ha="left", va="bottom",
                      xytext=(3, 2), textcoords="offset points")
    ax_g.set_xlabel("Overall failure rate", fontsize=9)
    ax_g.set_ylabel("% failures that are shared\n(≥3 top models fail)", fontsize=9)
    ax_g.set_title("(G) Shared (hard) failures per model", fontsize=9)

    # Panel H: Hard question analysis — questions failed by ≥X% of top models
    ax_h = fig.add_subplot(gs[2, 2])
    thresholds = np.arange(0, top_k + 1)
    obs_cumul = [(top_fail_counts >= t).sum() for t in thresholds]
    null_cumul_mean = [null_counts.mean(axis=0) >= t for t in thresholds]
    null_cumul_mean = [(null_counts >= t).mean(axis=0).sum() for t in thresholds]

    ax_h.plot(thresholds / top_k * 100, obs_cumul, "o-", color="steelblue",
              linewidth=1.5, markersize=4, label="Observed")
    ax_h.plot(thresholds / top_k * 100, null_cumul_mean, "s--", color="lightcoral",
              linewidth=1.5, markersize=4, label="Null (independent)")
    ax_h.set_xlabel("Threshold: % of top models failing", fontsize=9)
    ax_h.set_ylabel("# questions above threshold", fontsize=9)
    ax_h.set_title("(H) How many questions ≥X% of top\nmodels consistently fail?", fontsize=9)
    ax_h.legend(fontsize=7)

                bbox_inches="tight", dpi=150)
    plt.savefig(out_dir / f"saturation_{ds_name.replace('+', '_plus_')}.png",
                bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\n  → Saved figure: saturation_{ds_name}.png")

    return {
        "obs_jac_mean": obs_off.mean(),
        "exp_jac_mean": exp_off.mean(),
        "lift_mean": np.nanmean(lift_off),
        "n_all_fail": (top_fail_counts == top_k).sum(),
        "n_none_fail": (top_fail_counts == 0).sum(),
        "n_questions": len(q_cols),
        "n_models_total": len(df),
    }


# ── Cross-dataset: do models fail on the same questions across datasets? ────
# (Only possible for models that appear in both datasets.)

def cross_dataset_analysis(df_m, q_m, df_b, q_b, top_k, out_dir):
    """
    For models in the top-K of BOTH datasets, compare failure correlation
    within-dataset vs. across-dataset.
    """
    # Find common models
    df_m = df_m.copy()
    df_b = df_b.copy()
    df_m["acc_m"] = df_m[q_m].mean(axis=1)
    df_b["acc_b"] = df_b[q_b].mean(axis=1)

    top_m = set(df_m.nlargest(top_k, "acc_m")["model"])
    top_b = set(df_b.nlargest(top_k, "acc_b")["model"])
    common = top_m & top_b
    print(f"\nModels in top-{top_k} of BOTH datasets: {len(common)}")
    if len(common) < 3:
        print("  Not enough overlap for cross-dataset analysis.")
        return
    for m in sorted(common):
        acc_m = df_m.loc[df_m["model"] == m, "acc_m"].values[0]
        acc_b = df_b.loc[df_b["model"] == m, "acc_b"].values[0]
        print(f"  {m}  mmlu={acc_m:.3f}  bbh+={acc_b:.3f}")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = {}
    loaded = {}

    for ds_name, path in DATASETS.items():
        print(f"\nLoading {ds_name}...")
        df, q_cols = load_data(path)
        loaded[ds_name] = (df, q_cols)
        results[ds_name] = plot_dataset(ds_name, df, q_cols, TOP_K, OUT_DIR)

    # Summary table
    print("\n\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for ds_name, r in results.items():
        print(f"\n{ds_name}:")
        print(f"  Obs Jaccard (mean):      {r['obs_jac_mean']:.3f}")
        print(f"  Exp Jaccard (mean):      {r['exp_jac_mean']:.3f}")
        print(f"  Lift (obs/exp):          {r['lift_mean']:.3f}")
        print(f"  Questions ALL top fail:  {r['n_all_fail']}")
        print(f"  Questions NONE top fail: {r['n_none_fail']}")

    # Cross-dataset overlap
    cross_dataset_analysis(
        loaded["mmlu-pro"][0], loaded["mmlu-pro"][1],
        loaded["bbh+"][0], loaded["bbh+"][1],
        TOP_K, OUT_DIR
    )
