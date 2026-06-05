"""Accuracy-sorted plots colored by the question-level tests.

Each model point/bar is colored on a continuous blue-to-red log scale by its
test p-value (red = small p, blue = large p). Untested models (empty reference
bucket) are gray. Produced for both the solve and the fail tests.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from pathlib import Path

DATA_PATH = Path("data/processed/mmlu-pro/M1.csv")
FIG_DIR = Path("report/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
META_COLS = ["model", "created_date", "sha"]
B = 10_000
FLOOR = 1.0 / (B + 1)
CMAP = "RdBu"           # low (small p) -> red, high (large p) -> blue
NORM = LogNorm(vmin=FLOOR, vmax=1.0)

# (csv, p-value column, filename tag, colorbar label)
TESTS = [
    ("solve_test_all.csv", "pval_solve", "sig",
     "Solve-test $p$-value", "solve test"),
    ("fail_test_all.csv", "pval_fail", "fail",
     "Fail-test $p$-value", "fail test"),
]

# ----------------------------------------------------------------------------
# Accuracy + rank (shared)
# ----------------------------------------------------------------------------
base = pd.read_csv(DATA_PATH)
q_cols = [c for c in base.columns if c not in META_COLS]
base["acc"] = base[q_cols].mean(axis=1)
base = base.sort_values("acc", kind="stable").reset_index(drop=True)
base["rank"] = np.arange(len(base))


def style(ax, title):
    ax.set_xlabel("Models (rank by increasing mean accuracy)", fontsize=12)
    ax.set_ylabel(r"Mean accuracy $\hat p_m$", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(True, axis="y", alpha=0.3)
    ax.margins(x=0.005)


def add_cbar(fig, ax, label):
    sm = cm.ScalarMappable(cmap=CMAP, norm=NORM)
    cbar = fig.colorbar(sm, ax=ax, pad=0.01)
    cbar.set_label(label, fontsize=11)


for csv, pcol, tag, clabel, tname in TESTS:
    df = base.merge(pd.read_csv(csv)[["model", pcol]], on="model", how="left")
    df["pclip"] = df[pcol].clip(lower=FLOOR)
    untested_all = df[pcol].isna()

    # All models: bar plot
    colors = plt.get_cmap(CMAP)(NORM(df["pclip"].to_numpy()))
    colors[untested_all.to_numpy()] = [0.83, 0.83, 0.83, 1.0]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(df["rank"], df["acc"], width=1.0, color=colors)
    add_cbar(fig, ax, clabel)
    ax.legend(handles=[Line2D([], [], marker="s", ls="", mfc="lightgray",
              mec="lightgray", label="not tested ($|R_m|=0$)")],
              fontsize=9, loc="upper left")
    style(ax, f"MMLU-Pro: mean accuracy, all models (colored by {tname} "
              "$p$-value)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"accuracy_sorted_{tag}_all.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print(f"Saved: accuracy_sorted_{tag}_all.png")

    # Top-100 and top-20: scatter
    for top_k in (100, 20):
        sub = df.iloc[-top_k:]
        unt = sub[pcol].isna()
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(sub["rank"], sub["acc"], "-", lw=0.8, color="lightgray",
                zorder=1)
        ax.scatter(sub.loc[unt, "rank"], sub.loc[unt, "acc"], c="lightgray",
                   s=45, zorder=2, edgecolors="white", linewidths=0.5)
        ax.scatter(sub.loc[~unt, "rank"], sub.loc[~unt, "acc"],
                   c=sub.loc[~unt, "pclip"], cmap=CMAP, norm=NORM, s=45,
                   zorder=3, edgecolors="white", linewidths=0.5)
        add_cbar(fig, ax, clabel)
        style(ax, f"MMLU-Pro: mean accuracy, top {top_k} models (colored by "
                  f"{tname} $p$-value)")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"accuracy_sorted_{tag}_top{top_k}.png", dpi=150,
                    bbox_inches="tight")
        plt.close()
        print(f"Saved: accuracy_sorted_{tag}_top{top_k}.png")

    n_sig = (df[pcol] < 0.05).sum()
    print(f"  {tname}: {int(df[pcol].notna().sum())} tested, "
          f"{int(n_sig)} significant at 0.05\n")
