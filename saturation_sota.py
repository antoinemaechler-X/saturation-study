"""
Saturation analysis on the SOTA trajectory only.

Only models that were SOTA at some point matter. Apply the definition:
    Core_k = F_1 ∩ F_2 ∩ ... ∩ F_k
    Precision_k = |F_k ∩ Core_{1..k-1}| / |F_k|    (leave-one-out, non-trivial)
    Baseline_k  = |Core_{1..k-1}| / N               (random baseline)
    SI_k        = (Precision_k − Baseline_k) / (1 − Baseline_k)

Leave-one-out: Core_{1..k-1} is built WITHOUT F_k, so Core ⊄ F_k in general.
Both precision and recall are now non-trivial.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import hypergeom
from pathlib import Path

DATA_DIR = Path("data/processed")
OUT_DIR  = Path(".")
META_COLS = ["model", "created_date", "sha"]


def load(path):
    df = pd.read_csv(path)
    q = [c for c in df.columns if c not in META_COLS]
    df["acc"] = df[q].mean(axis=1)
    df["created_date"] = pd.to_datetime(df["created_date"], utc=True)
    return df, q


def sota_trajectory(df, q_cols):
    """Return rows of SOTA models in chronological order."""
    df_s = df.sort_values("created_date").reset_index(drop=True)
    best, rows = -1, []
    for _, r in df_s.iterrows():
        if r["acc"] > best:
            best = r["acc"]
            rows.append(r)
    return rows


def fv(row, q_cols):
    return (row[q_cols].values == 0).astype(bool)


def analyze(ds_name, sota_rows, q_cols):
    N = len(q_cols)
    records = []
    running_core = None   # Core_{1..k-1}, built WITHOUT current model

    for k, row in enumerate(sota_rows):
        f = fv(row, q_cols)

        if k == 0:
            # No prior core — precision undefined; set to 1 by convention (all failures are "new")
            n_core_before = N
            n_inter       = f.sum()
            prec          = 1.0
            baseline      = 1.0
            si            = 0.0
            recall        = 1.0
            z, pval       = np.nan, np.nan
            running_core  = f.copy()
        else:
            core_before   = running_core.copy()
            n_core_before = int(core_before.sum())
            n_Fk          = int(f.sum())
            n_inter       = int((f & core_before).sum())

            prec     = n_inter / n_Fk   if n_Fk > 0          else 0.0
            recall   = n_inter / n_core_before if n_core_before > 0 else 0.0
            baseline = n_core_before / N
            denom    = 1 - baseline
            si       = float(np.clip((prec - baseline) / denom, -1, 2)) if denom > 0 else 0.0

            dist = hypergeom(N, n_core_before, n_Fk)
            z    = float((n_inter - dist.mean()) / dist.std()) if dist.std() > 0 else np.inf
            pval = float(1 - dist.cdf(n_inter - 1))

            running_core = running_core & f

        records.append({
            "k":             k + 1,
            "date":          str(row["created_date"])[:10],
            "model":         row["model"].split("__")[-1],
            "acc":           row["acc"],
            "n_Fk":          int(f.sum()),
            "n_core_before": int(n_core_before),
            "n_core_after":  int(running_core.sum()),
            "n_inter":       int(n_inter),
            "precision":     prec,
            "recall":        recall,
            "baseline":      baseline,
            "sat_index":     si,
            "z_score":       z,
            "p_value":       pval,
            "pct_Fk":        f.sum() / N,
            "pct_core_before": n_core_before / N,
        })

    return pd.DataFrame(records)


def plot_sota_saturation(ds_name, traj_df, out_dir):
    fig = plt.figure(figsize=(18, 12))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.38)
    fig.suptitle(
        f"Saturation on SOTA Trajectory — {ds_name}\n"
        r"Only models that were ever SOTA  |  "
        r"Core$_k$ = $\bigcap_{i \leq k} F_i$  |  "
        r"Precision$_k = |F_k \cap \mathrm{Core}_{<k}| \;/\; |F_k|$",
        fontsize=12, y=1.01
    )

    N      = traj_df["n_Fk"].iloc[0] + (traj_df["n_core_before"].iloc[0] - traj_df["n_inter"].iloc[0])
    # Recover N from baseline of first non-trivial step
    N_q    = traj_df.loc[traj_df["k"] == 2, "n_core_before"].values[0] / \
             traj_df.loc[traj_df["k"] == 2, "baseline"].values[0] \
             if len(traj_df) > 1 else traj_df["n_Fk"].iloc[0]

    ks      = traj_df["k"].values
    accs    = traj_df["acc"].values
    labels  = [f"k={r.k}\n{r.model[:18]}\n{r.date}" for r in traj_df.itertuples()]
    colors  = plt.cm.plasma(np.linspace(0.1, 0.9, len(ks)))

    # ── Panel A: Precision + baseline + recall ────────────────────────────
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(ks[1:], traj_df["precision"].values[1:],  "o-",  color="steelblue", lw=2, ms=8,
            label="Precision  |F_k ∩ Core<k| / |F_k|")
    ax.plot(ks[1:], traj_df["recall"].values[1:],     "s--", color="darkorange", lw=2, ms=8,
            label="Recall  |F_k ∩ Core<k| / |Core<k|")
    ax.plot(ks[1:], traj_df["baseline"].values[1:],   "k:",  lw=1.5, alpha=0.6,
            label="Random baseline  |Core<k| / N")
    ax.fill_between(ks[1:], traj_df["baseline"].values[1:], traj_df["precision"].values[1:],
                    alpha=0.18, color="steelblue", label="Excess above baseline")
    ax.set_xticks(ks[1:])
    ax.set_xticklabels(labels[1:], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("(A) Saturation precision and recall across SOTA steps\n"
                 "Precision > baseline → failures concentrate on historically hard questions", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")

    # ── Panel B: Normalized saturation index ─────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    si_vals = traj_df["sat_index"].values[1:]
    bars = ax.bar(ks[1:], si_vals, color=[colors[i] for i in range(1, len(ks))], alpha=0.85)
    ax.axhline(0.0,  color="gray",       lw=1,   linestyle=":", alpha=0.5)
    ax.axhline(0.5,  color="orange",     lw=1.2, linestyle="--", label="SI = 0.5")
    ax.axhline(0.8,  color="red",        lw=1.2, linestyle="--", label="SI = 0.8")
    for bar, val in zip(bars, si_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.2f}", ha="center", fontsize=8)
    ax.set_xticks(ks[1:])
    ax.set_xticklabels([f"k={k}" for k in ks[1:]], fontsize=8)
    ax.set_ylabel("Normalized saturation index SI", fontsize=9)
    ax.set_title("(B) SI per SOTA step\n0=random, 1=fully saturated", fontsize=9)
    ax.set_ylim(-0.1, 1.1)
    ax.legend(fontsize=7)

    # ── Panel C: Question decomposition stackplot ─────────────────────────
    ax = fig.add_subplot(gs[1, :2])
    # Approximate N_total
    N_total = int(round(traj_df.loc[traj_df["k"]==2, "n_core_before"].values[0] /
                        traj_df.loc[traj_df["k"]==2, "baseline"].values[0])) if len(traj_df) > 1 else int(traj_df["n_Fk"].max())

    pct_correct  = (N_total - traj_df["n_Fk"].values) / N_total * 100
    pct_inter    = traj_df["n_inter"].values / N_total * 100           # F_k ∩ Core_{<k}
    pct_solo     = (traj_df["n_Fk"].values - traj_df["n_inter"].values) / N_total * 100  # F_k only

    ax.stackplot(ks, pct_correct, pct_solo, pct_inter,
                 labels=["Correct ✓", "New failures (not in past Core)", "Stuck ✗ (F_k ∩ Core<k)"],
                 colors=["#81C784", "#FFB74D", "#E57373"], alpha=0.85)
    ax.set_xticks(ks)
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("% of all questions", fontsize=10)
    ax.set_title("(C) Question decomposition across SOTA steps\n"
                 "Red = stuck in past Core;  Orange = new failures not previously in Core", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")

    # ── Panel D: Core shrinkage ───────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    core_before_pct = traj_df["pct_core_before"].values * 100
    core_after_pct  = traj_df["n_core_after"].values / N_total * 100
    ax.plot(ks, core_before_pct, "o-", color="steelblue", lw=2, ms=7, label="|Core<k| before step")
    ax.plot(ks, core_after_pct,  "s--", color="salmon",  lw=2, ms=7, label="|Core≤k| after step")
    ax.fill_between(ks, core_after_pct, core_before_pct, alpha=0.2, color="steelblue",
                    label="Questions solved by step k")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"k={k}" for k in ks], fontsize=8)
    ax.set_ylabel("% of questions", fontsize=9)
    ax.set_title("(D) Core shrinkage\nBlue = questions no SOTA ever solved", fontsize=9)
    ax.legend(fontsize=7)

    # ── Panel E: z-score of the saturation test ──────────────────────────
    ax = fig.add_subplot(gs[2, :2])
    z_vals = traj_df["z_score"].values[1:]
    ax.bar(ks[1:], z_vals, color=[colors[i] for i in range(1, len(ks))], alpha=0.85)
    ax.axhline(1.96, color="red",     lw=1.5, linestyle="--", label="z=1.96 (p=0.05)")
    ax.axhline(3.09, color="darkred", lw=1.5, linestyle="--", label="z=3.09 (p=0.001)")
    for i, (k, z) in enumerate(zip(ks[1:], z_vals)):
        pval = traj_df["p_value"].values[i+1]
        stars = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
        ax.text(k, z + 0.5, stars, ha="center", fontsize=9, color="darkred")
    ax.set_xticks(ks[1:])
    ax.set_xticklabels(labels[1:], fontsize=7)
    ax.set_ylabel("z-score", fontsize=10)
    ax.set_title("(E) Statistical test: is new SOTA's failure set concentrated on past Core?\n"
                 "H₀: failures uniform at random  |  H₁: failures on Core (z >> 1.96)", fontsize=9)
    ax.legend(fontsize=7)

    # ── Panel F: Accuracy gain vs Core reduction ──────────────────────────
    ax = fig.add_subplot(gs[2, 2])
    dacc  = np.diff(accs)
    dcore = -np.diff(traj_df["n_core_after"].values)  # positive = core shrank
    ax.scatter(dacc * 100, dcore / N_total * 100,
               c=ks[1:], cmap="plasma", s=80, zorder=3, edgecolors="k", linewidths=0.5)
    for i, (da, dc) in enumerate(zip(dacc, dcore)):
        ax.annotate(traj_df["model"].iloc[i+1][:18],
                    (da * 100, dc / N_total * 100),
                    fontsize=6, xytext=(4, 3), textcoords="offset points")
    ax.axhline(0, color="gray", lw=0.8, linestyle=":")
    ax.axvline(0, color="gray", lw=0.8, linestyle=":")
    ax.set_xlabel("Accuracy gain vs previous SOTA (%)", fontsize=9)
    ax.set_ylabel("Core shrinkage (% questions solved)", fontsize=9)
    ax.set_title("(F) Accuracy gain vs Core shrinkage\nTop-right = major benchmark progress", fontsize=9)

    plt.savefig(out_dir / f"sat_sota_{ds_name.replace('+','plus')}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  → sat_sota_{ds_name}.png")


if __name__ == "__main__":
    datasets = {
        "mmlu-pro": DATA_DIR / "mmlu-pro"                        / "M1.csv",
        "bbh+":     DATA_DIR / "bbh+gpqa+ifeval+math+musr" / "M1.csv",
    }

    for ds_name, path in datasets.items():
        print(f"\n=== {ds_name} ===")
        df, q_cols = load(path)
        sota_rows  = sota_trajectory(df, q_cols)
        traj_df    = analyze(ds_name, sota_rows, q_cols)

        print(traj_df[["k", "date", "model", "acc",
                        "n_Fk", "n_core_before", "n_inter",
                        "precision", "recall", "baseline", "sat_index",
                        "z_score", "p_value"]].to_string(index=False))

        plot_sota_saturation(ds_name, traj_df, OUT_DIR)
