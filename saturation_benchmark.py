"""
Benchmark saturation over time.

Core idea (PhD student's definition, applied to the whole field):
    At each point in time t, define:
        Core_t = ∩_{s ≤ t} F_s   (intersection of ALL models' failure sets up to time t)
        F_t*   = failure set of the best model at time t

    Saturation at time t = similarity(F_t*, Core_{t-1})
                         = |F_t* ∩ Core_{t-1}| / |F_t*|  (precision)

    As time progresses, does the best model's failure set look more and more
    like the accumulated "irrecoverable" Core?

This is benchmark saturation: a property of the BENCHMARK, not a single model family.

We also look at:
  - How the Core itself shrinks over time (what fraction of questions remain
    "unconquered" by everyone?)
  - Generational org families: Meta LLaMA, Mistral, Qwen, Google Gemma
    (coarser than before, grouped by org/generation, not fine-tuning iterations)
  - The leave-one-out test: for model at time t, is |F_t ∩ Core_{<t}|/|F_t|
    significantly larger than |Core_{<t}|/N (random baseline)?
    Now Core_{<t} is built WITHOUT F_t, so Core_{<t} ⊄ F_t in general —
    the test is non-trivial and the baseline is meaningful.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import hypergeom
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path("data/processed")
OUT_DIR = Path(".")
META_COLS = ["model", "created_date", "sha"]

# ── Org families (generational, not fine-tuning iterations) ─────────────────
ORG_FAMILIES = {
    "Meta LLaMA": "meta-llama__",
    "Mistral AI": "mistralai__",
    "Google Gemma": "google__gemma",
    "Qwen (Alibaba)": "Qwen__Qwen",
    "IBM Granite": "ibm-granite__",
}


def load(path):
    df = pd.read_csv(path)
    q_cols = [c for c in df.columns if c not in META_COLS]
    df["acc"] = df[q_cols].mean(axis=1)
    df["created_date"] = pd.to_datetime(df["created_date"], utc=True)
    return df, q_cols


def fvec(row, q_cols):
    return (row[q_cols].values == 0).astype(bool)


# ════════════════════════════════════════════════════════════════════════════
# 1. Benchmark saturation over time
# ════════════════════════════════════════════════════════════════════════════

def benchmark_over_time(df, q_cols, smoothing=7):
    """
    Sort all models by release date.
    At each step t:
      - Core_{<t} = ∩ F_s for all s < t  (built WITHOUT model t)
      - Precision_t = |F_t ∩ Core_{<t}| / |F_t|
      - Baseline_t  = |Core_{<t}| / N        (random baseline — meaningful here!)
      - SI_t = (Precision_t − Baseline_t) / (1 − Baseline_t)
      - Also track: best model acc so far, core size over time
    """
    N = len(q_cols)
    df_sorted = df.sort_values("created_date").reset_index(drop=True)

    # Build running Core: start with all questions failing for everyone
    # Core_t = intersection of F_1, ..., F_t
    running_core = np.ones(N, dtype=bool)  # will intersect in
    core_history = []   # core AFTER adding model t

    records = []
    for t, row in df_sorted.iterrows():
        fv = fvec(row, q_cols)

        # Core_{<t}: built from all models BEFORE this one
        core_before = running_core.copy()
        n_core_before = core_before.sum()

        n_Fk = fv.sum()
        n_inter = (fv & core_before).sum()

        prec = n_inter / n_Fk if n_Fk > 0 else 0.0
        baseline = n_core_before / N

        denom = 1 - baseline
        si = (prec - baseline) / denom if denom > 0 else 0.0

        # Hypergeometric test: H0 = F_t is random subset of N questions
        dist = hypergeom(N, n_core_before, n_Fk)
        z = (n_inter - dist.mean()) / dist.std() if dist.std() > 0 else 0.0
        p_value = 1 - dist.cdf(n_inter - 1)

        records.append({
            "date": row["created_date"],
            "model": row["model"],
            "acc": row["acc"],
            "n_Fk": int(n_Fk),
            "n_core_before": int(n_core_before),
            "n_inter": int(n_inter),
            "precision": prec,
            "baseline": baseline,
            "sat_index": float(np.clip(si, -0.5, 1.5)),
            "z_score": float(z),
            "p_value": float(p_value),
        })

        # Update running core (include this model)
        running_core = running_core & fv

    result_df = pd.DataFrame(records)
    result_df["date"] = pd.to_datetime(result_df["date"])

    # Rolling best accuracy (best seen so far)
    result_df["best_acc_so_far"] = result_df["acc"].cummax()

    # Rolling best model's SI (use rolling window to track SOTA)
    # Identify the best model released each week
    result_df["week"] = result_df["date"].dt.to_period("W")
    return result_df


# ════════════════════════════════════════════════════════════════════════════
# 2. Org family saturation (generational families)
# ════════════════════════════════════════════════════════════════════════════

def org_family_saturation(df, q_cols, family_name, prefix):
    """
    Filter models matching prefix, sort by acc (proxy for generation when no
    clear version number), compute saturation trajectory.
    """
    N = len(q_cols)
    subset = df[df["model"].str.startswith(prefix)].sort_values("acc").reset_index(drop=True)
    if len(subset) < 2:
        return None

    records = []
    running_core = fvec(subset.iloc[0], q_cols)

    for k, (_, row) in enumerate(subset.iterrows()):
        fv = fvec(row, q_cols)
        core_before = running_core.copy()
        n_core = core_before.sum()

        if k > 0:
            running_core = running_core & fv

        n_Fk = fv.sum()
        n_inter = (fv & core_before).sum()
        prec = n_inter / n_Fk if n_Fk > 0 else 0.0
        baseline = n_core / N
        denom = 1 - baseline
        si = float(np.clip((prec - baseline) / denom if denom > 0 else 0.0, -0.5, 1.5))

        records.append({
            "k": k,
            "model": row["model"].replace(prefix, "").replace("__", ""),
            "acc": row["acc"],
            "precision": prec,
            "baseline": baseline,
            "sat_index": si,
            "n_Fk": int(n_Fk),
            "n_core": int(n_core),
            "n_inter": int(n_inter),
            "core_after": int(running_core.sum()),
        })

    return pd.DataFrame(records)


# ════════════════════════════════════════════════════════════════════════════
# Plotting
# ════════════════════════════════════════════════════════════════════════════

def figure_benchmark_over_time(ds_name, bt_df, q_cols, out_dir):
    N = len(q_cols)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    fig.suptitle(
        f"Benchmark Saturation Over Time — {ds_name}\n"
        r"$S_t = |F_t \cap \mathrm{Core}_{<t}| \;/\; |F_t|$  vs  baseline $= |\mathrm{Core}_{<t}|/N$",
        fontsize=12, y=1.01
    )

    dates = bt_df["date"].values
    # ── A: Core size over time ───────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(bt_df["date"], bt_df["n_core_before"] / N * 100,
            color="steelblue", lw=1.5, label="|Core| (% questions)")
    ax.fill_between(bt_df["date"], bt_df["n_core_before"] / N * 100,
                    alpha=0.2, color="steelblue")
    ax.set_ylabel("Core size (% of questions)", fontsize=9)
    ax.set_xlabel("")
    ax.set_title("(A) Core shrinks over time\n"
                 "Questions no model has ever gotten right", fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(bt_df["date"], bt_df["best_acc_so_far"], color="darkgreen",
             lw=1.5, alpha=0.7, linestyle="--")
    ax2.set_ylabel("Best accuracy so far", fontsize=8, color="darkgreen")
    ax.tick_params(axis="x", rotation=30, labelsize=7)

    # ── B: Precision over time (all models + SOTA envelope) ─────────────────
    ax = axes[0, 1]
    ax.scatter(bt_df["date"], bt_df["precision"], s=4, alpha=0.25, color="lightgray",
               label="All models", zorder=1)
    ax.plot(bt_df["date"], bt_df["baseline"], color="red", lw=1.5, linestyle="--",
            label="Random baseline = |Core|/N", zorder=3)

    # Best model each week
    weekly_best = (bt_df.groupby("week", observed=True)
                   .apply(lambda g: g.loc[g["precision"].idxmax()])
                   .reset_index(drop=True))
    ax.scatter(weekly_best["date"], weekly_best["precision"], s=25, color="steelblue",
               zorder=4, label="Best model (weekly)")
    ax.plot(bt_df["date"], bt_df["precision"].rolling(50, center=True).mean(),
            color="navy", lw=2, alpha=0.8, label="Rolling mean (50)")

    ax.set_ylabel("Saturation precision |F_t ∩ Core| / |F_t|", fontsize=9)
    ax.set_title("(B) Precision over time\n"
                 "Red = random baseline (if fails were uniform)", fontsize=9)
    ax.legend(fontsize=6)
    ax.tick_params(axis="x", rotation=30, labelsize=7)

    # ── C: Normalized SI over time ───────────────────────────────────────────
    ax = axes[0, 2]
    ax.scatter(bt_df["date"], bt_df["sat_index"].clip(0, 1.2), s=4, alpha=0.25,
               color="lightgray", zorder=1)
    ax.plot(bt_df["date"], bt_df["sat_index"].clip(0, 1.2).rolling(50, center=True).mean(),
            color="darkorange", lw=2, alpha=0.9, label="Rolling mean (50)")
    ax.axhline(0.0, color="gray", lw=0.8, linestyle=":", alpha=0.5)
    ax.axhline(0.5, color="orange", lw=1, linestyle="--", alpha=0.7, label="SI = 0.5")
    ax.axhline(0.8, color="red", lw=1, linestyle="--", alpha=0.7, label="SI = 0.8 (near saturated)")
    ax.set_ylabel("Normalized saturation index SI", fontsize=9)
    ax.set_title("(C) SI over time\n0 = random, 1 = fully saturated", fontsize=9)
    ax.legend(fontsize=7)
    ax.tick_params(axis="x", rotation=30, labelsize=7)

    # ── D: z-score distribution — is the test meaningful? ───────────────────
    ax = axes[1, 0]
    z_vals = bt_df["z_score"].replace([np.inf, -np.inf], np.nan).dropna().clip(-5, 80)
    ax.hist(z_vals, bins=60, color="steelblue", alpha=0.8, edgecolor="white")
    ax.axvline(1.96, color="red", lw=1.5, linestyle="--", label="p=0.05")
    ax.axvline(3.09, color="darkred", lw=1.5, linestyle="--", label="p=0.001")
    ax.set_xlabel("z-score of saturation test", fontsize=9)
    ax.set_ylabel("# models", fontsize=9)
    pct = (bt_df["z_score"].replace([np.inf], 100) > 1.96).mean() * 100
    ax.set_title(f"(D) Saturation test z-scores\n{pct:.0f}% of models: z > 1.96 (p < 0.05)", fontsize=9)
    ax.legend(fontsize=7)

    # ── E: Precision vs accuracy colored by time ─────────────────────────────
    ax = axes[1, 1]
    time_numeric = (bt_df["date"] - bt_df["date"].min()).dt.days.values
    sc = ax.scatter(bt_df["acc"], bt_df["precision"], c=time_numeric, cmap="viridis",
                    s=8, alpha=0.4, vmin=0)
    plt.colorbar(sc, ax=ax, label="Days since first model")
    ax.plot(bt_df["baseline"], bt_df["baseline"], "r-", lw=1, alpha=0.5,
            label="precision = baseline (random)")
    ax.set_xlabel("Model accuracy", fontsize=9)
    ax.set_ylabel("Saturation precision", fontsize=9)
    ax.set_title("(E) Precision vs accuracy, colored by time\n"
                 "(newer models = yellow, older = purple)", fontsize=9)
    ax.legend(fontsize=7)

    # ── F: Baseline vs precision scatter (the key diagnostic) ────────────────
    ax = axes[1, 2]
    # Baseline shrinks as Core shrinks. Precision should exceed baseline.
    ax.scatter(bt_df["baseline"] * 100, bt_df["precision"] * 100,
               c=bt_df["acc"], cmap="RdYlGn", s=8, alpha=0.4,
               vmin=bt_df["acc"].quantile(0.1), vmax=bt_df["acc"].quantile(0.9))
    lim = max(bt_df["baseline"].max(), bt_df["precision"].max()) * 100 + 2
    ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.5, label="precision = baseline")
    sm = plt.cm.ScalarMappable(cmap="RdYlGn",
                                norm=plt.Normalize(bt_df["acc"].quantile(0.1),
                                                   bt_df["acc"].quantile(0.9)))
    plt.colorbar(sm, ax=ax, label="accuracy")
    ax.set_xlabel("Random baseline = |Core_t|/N  (%)", fontsize=9)
    ax.set_ylabel("Observed precision  |F_t ∩ Core_t| / |F_t|  (%)", fontsize=9)
    ax.set_title("(F) Precision vs baseline\nPoints above diagonal = failures concentrated on Core\n"
                 "Green = high-acc models", fontsize=8)
    ax.legend(fontsize=7)

    plt.tight_layout()
    out = out_dir / f"sat_over_time_{ds_name.replace('+','plus')}"
    plt.savefig(f"{out}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  → {out.name}.png")


def figure_org_families(ds_name, df, q_cols, out_dir):
    """Saturation trajectories for major org families."""
    N = len(q_cols)

    fig, axes = plt.subplots(2, len(ORG_FAMILIES), figsize=(4 * len(ORG_FAMILIES), 9))
    fig.suptitle(
        f"Generational Org Families — {ds_name}  (models ordered by accuracy as proxy for generation)",
        fontsize=11, y=1.01
    )

    COLORS = ["#1565C0", "#2E7D32", "#6A1B9A", "#E65100", "#37474F"]

    for col, (fname, prefix) in enumerate(ORG_FAMILIES.items()):
        traj = org_family_saturation(df, q_cols, fname, prefix)
        if traj is None or len(traj) < 2:
            axes[0, col].set_visible(False)
            axes[1, col].set_visible(False)
            continue

        color = COLORS[col % len(COLORS)]
        ks = traj["k"].values
        short_names = [n[:18] for n in traj["model"].values]

        # Top row: precision + baseline + SI
        ax = axes[0, col]
        ax.plot(ks, traj["precision"], "o-", color=color, lw=2, ms=6, label="precision")
        ax.plot(ks, traj["baseline"], "r--", lw=1.2, alpha=0.8, label="random baseline")
        ax.fill_between(ks, traj["baseline"], traj["precision"],
                        alpha=0.2, color=color, label="excess above baseline")
        ax2 = ax.twinx()
        ax2.plot(ks, traj["sat_index"].clip(0, 1.2), "^--", color="darkorange",
                 lw=1.5, ms=5, label="SI")
        ax2.axhline(0.8, color="darkorange", lw=0.7, linestyle=":", alpha=0.6)
        ax2.set_ylim(0, 1.3)
        ax2.set_ylabel("SI", fontsize=8, color="darkorange")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(ks)
        ax.set_xticklabels(short_names, rotation=60, ha="right", fontsize=5)
        ax.set_title(f"{fname}\n({len(traj)} models, acc {traj['acc'].min():.2f}→{traj['acc'].max():.2f})",
                     fontsize=8)
        ax.set_ylabel("Precision", fontsize=9)
        lines1, lbl1 = ax.get_legend_handles_labels()
        lines2, lbl2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, lbl1 + lbl2, fontsize=5, loc="lower right")

        # Bottom row: question decomposition
        ax = axes[1, col]
        # n_inter = overlap (solvable from prev perspective)
        # n_core = how much of core this model hits
        pct_inter = traj["n_inter"].values / N * 100       # F_t ∩ Core (shared hard)
        pct_solo = (traj["n_Fk"].values - traj["n_inter"].values) / N * 100  # F_t \ Core (new failures)
        pct_correct = (N - traj["n_Fk"].values) / N * 100

        ax.stackplot(ks,
                     pct_correct,
                     pct_solo,
                     pct_inter,
                     labels=["Correct ✓", "F_t only (not in past Core)", "F_t ∩ Core (stuck)"],
                     colors=["#81C784", "#FFB74D", "#E57373"],
                     alpha=0.85)
        ax.set_xticks(ks)
        ax.set_xticklabels(short_names, rotation=60, ha="right", fontsize=5)
        ax.set_ylabel("% of all questions", fontsize=8)
        ax.set_title("Failure decomposition", fontsize=8)
        if col == 0:
            ax.legend(fontsize=5, loc="upper right")

        print(f"\n  {fname}:")
        print(traj[["k", "model", "acc", "n_Fk", "n_core", "precision", "baseline", "sat_index"]].to_string(index=False))

    plt.tight_layout()
    out = out_dir / f"sat_org_families_{ds_name.replace('+','plus')}"
    plt.savefig(f"{out}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\n  → {out.name}.png")


def figure_sota_saturation(ds_name, bt_df, q_cols, out_dir):
    """
    Focus only on the SOTA (best model) at each date.
    Show how the SOTA's saturation evolves over time.
    """
    N = len(q_cols)

    # At each date, keep only the model with highest accuracy up to that date
    bt_df = bt_df.sort_values("date").reset_index(drop=True)
    sota_idx = []
    best_so_far = -1
    for i, row in bt_df.iterrows():
        if row["acc"] > best_so_far:
            best_so_far = row["acc"]
            sota_idx.append(i)

    sota_df = bt_df.loc[sota_idx].reset_index(drop=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"SOTA Saturation Over Time — {ds_name}\n"
                 f"(tracking only the best model at each point)", fontsize=11)

    dates = sota_df["date"]
    labels = [f"{row['date'].date()}\n{row['model'].split('__')[-1][:20]}"
              for _, row in sota_df.iterrows()]

    # A: SOTA precision and baseline
    ax = axes[0]
    ax.plot(dates, sota_df["precision"], "o-", color="steelblue", lw=2, ms=8,
            label="SOTA precision")
    ax.plot(dates, sota_df["baseline"], "r--", lw=1.5, label="Random baseline")
    ax.fill_between(dates, sota_df["baseline"], sota_df["precision"],
                    alpha=0.25, color="steelblue", label="Excess (saturation signal)")
    for i, (d, p) in enumerate(zip(dates, sota_df["precision"])):
        ax.annotate(sota_df.iloc[i]["model"].split("__")[-1][:20],
                    (d, p), fontsize=5, rotation=30, ha="left",
                    xytext=(3, 3), textcoords="offset points")
    ax.set_ylabel("Saturation precision", fontsize=10)
    ax.set_title("(A) SOTA precision over time\nRed = random baseline", fontsize=9)
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=30, labelsize=7)

    # B: SOTA normalized SI
    ax = axes[1]
    ax.plot(dates, sota_df["sat_index"].clip(0, 1.2), "o-", color="darkorange",
            lw=2, ms=8)
    ax.axhline(0.5, color="gray", lw=1, linestyle="--", label="SI=0.5")
    ax.axhline(0.8, color="red", lw=1.2, linestyle="--", label="SI=0.8")
    ax.set_ylabel("Normalized saturation index SI", fontsize=10)
    ax.set_title("(B) SOTA saturation index over time\n0=random failures, 1=fully saturated", fontsize=9)
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=30, labelsize=7)

    # C: Core size remaining vs SOTA acc
    ax = axes[2]
    ax2 = ax.twinx()
    ax.plot(dates, sota_df["n_core_before"] / N * 100, "steelblue", lw=2,
            label="|Core| (% questions)")
    ax.fill_between(dates, sota_df["n_core_before"] / N * 100, alpha=0.2, color="steelblue")
    ax2.plot(dates, sota_df["acc"], "g--", lw=2, label="SOTA accuracy")
    ax.set_ylabel("Remaining Core size (%)", fontsize=9, color="steelblue")
    ax2.set_ylabel("SOTA accuracy", fontsize=9, color="green")
    ax.set_title("(C) Hard-question Core vs SOTA accuracy\n"
                 "Core shrinks as field progresses", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    ax2.legend(fontsize=8, loc="upper right")
    ax.tick_params(axis="x", rotation=30, labelsize=7)

    plt.tight_layout()
    out = out_dir / f"sat_sota_{ds_name.replace('+','plus')}"
    plt.savefig(f"{out}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  → {out.name}.png")

    print(f"\n  SOTA saturation progression:")
    print(sota_df[["date", "model", "acc", "n_core_before", "precision",
                   "baseline", "sat_index"]].to_string(index=False))
    return sota_df


if __name__ == "__main__":
    datasets = {
        "mmlu-pro": DATA_DIR / "mmlu-pro" / "M1.csv",
        "bbh+": DATA_DIR / "bbh+gpqa+ifeval+math+musr" / "M1.csv",
    }

    for ds_name, path in datasets.items():
        print(f"\n{'#'*60}\n# {ds_name}\n{'#'*60}")
        df, q_cols = load(path)
        N = len(q_cols)
        print(f"  {len(df)} models, {N} questions, dates {df['created_date'].min().date()} → {df['created_date'].max().date()}")

        print("\n  Computing benchmark saturation over time...")
        bt_df = benchmark_over_time(df, q_cols)
        figure_benchmark_over_time(ds_name, bt_df, q_cols, OUT_DIR)

        print("\n  SOTA saturation trajectory:")
        sota_df = figure_sota_saturation(ds_name, bt_df, q_cols, OUT_DIR)

        print("\n  Org families:")
        figure_org_families(ds_name, df, q_cols, OUT_DIR)
