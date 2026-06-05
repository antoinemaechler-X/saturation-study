"""Solve-test p-value per model with Monte Carlo error bars.

The MC estimate phat = (1 + #{T_b >= T_obs}) / (B+1) has standard deviation
    SD = sqrt( p (1-p) / B ),
i.e. it shrinks like 1/sqrt(B). We draw +/- 1 SD error bars (clipped at the
display floor for the log axis).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

CSV = Path("solve_test_all.csv")
FIG_DIR = Path("report/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
B = 10_000
FLOOR = 1.0 / (B + 1)
LEVEL = 0.05

df = pd.read_csv(CSV)
# recompute SD from p and B in case the column is absent (function of B)
if "pval_sd" not in df.columns:
    df["pval_sd"] = np.sqrt(df["pval_solve"] * (1 - df["pval_solve"]) / B)


def pval_plot(sub, fname, title, ms):
    p = sub["pval_solve"].clip(lower=FLOOR).to_numpy()
    sd = sub["pval_sd"].to_numpy()
    lo = np.maximum(p - sd, FLOOR / 2)                 # keep positive for log axis
    yerr = np.vstack([p - lo, sd])                     # asymmetric: [below, above]
    sig = sub["pval_solve"].to_numpy() < LEVEL
    x = sub["rank"].to_numpy()

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.errorbar(x, p, yerr=yerr, fmt="none", ecolor="gray", elinewidth=0.6,
                alpha=0.5, zorder=2, capsize=0)
    ax.scatter(x[~sig], p[~sig], s=ms, color="steelblue", zorder=3,
               label="not significant")
    ax.scatter(x[sig], p[sig], s=ms, color="crimson", zorder=3,
               label="$p<0.05$")
    ax.axhline(LEVEL, color="gray", ls="--", lw=1, label="0.05 level")
    ax.axhline(FLOOR, color="lightgray", ls=":", lw=1, label="MC floor $1/(B+1)$")
    ax.set_yscale("log")
    ax.set_xlabel("Model rank (by increasing mean accuracy)", fontsize=12)
    ax.set_ylabel(r"Solve-test $p$-value $\pm$ SD", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9, loc="center left")
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname}")


pval_plot(df, "solve_test_pval_all.png",
          rf"MMLU-Pro: solve-test $p$-value $\pm$ MC SD, all models "
          rf"($B={B}$, SD$=\sqrt{{p(1-p)/B}}$)", ms=12)

top100 = df.sort_values("rank").iloc[-100:]
pval_plot(top100, "solve_test_pval_top100.png",
          rf"MMLU-Pro: solve-test $p$-value $\pm$ MC SD, top 100 models "
          rf"($B={B}$, SD$=\sqrt{{p(1-p)/B}}$)", ms=35)

print(f"Max SD across models: {df['pval_sd'].max():.4f} "
      f"(at p~0.5); SD at floor: {np.sqrt(FLOOR*(1-FLOOR)/B):.2e}")
