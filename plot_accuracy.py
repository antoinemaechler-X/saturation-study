"""Two model-accuracy plots for MMLU-Pro.

1. Mean accuracy vs. models sorted by increasing mean accuracy (sorted curve).
2. Mean accuracy vs. release date (scatter), with a best-so-far (cummax) line.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

DATA_PATH = Path("data/processed/mmlu-pro/M1.csv")
FIG_DIR = Path("report/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
META_COLS = ["model", "created_date", "sha"]

# ----------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
q_cols = [c for c in df.columns if c not in META_COLS]
df["acc"] = df[q_cols].mean(axis=1)
df["created_date"] = pd.to_datetime(df["created_date"], utc=True)
n_models = len(df)
print(f"{n_models} models, {len(q_cols)} questions")

# ----------------------------------------------------------------------------
# Plot 1: mean accuracy, models sorted by increasing mean accuracy
# ----------------------------------------------------------------------------
acc_sorted = np.sort(df["acc"].to_numpy())

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(np.arange(n_models), acc_sorted, lw=1.2, color="steelblue")
ax.fill_between(np.arange(n_models), acc_sorted, alpha=0.2, color="steelblue")
ax.set_xlabel("Models (rank by increasing mean accuracy)", fontsize=12)
ax.set_ylabel(r"Mean accuracy $\hat p_m$", fontsize=12)
ax.set_title("MMLU-Pro: mean accuracy per model (sorted)", fontsize=14)
ax.grid(True, alpha=0.3)
ax.margins(x=0)
plt.tight_layout()
plt.savefig(FIG_DIR / "accuracy_sorted_mmlu-pro.png", dpi=150,
            bbox_inches="tight")
plt.close()
print("Saved: accuracy_sorted_mmlu-pro.png")

# Zoom: top K models
for top_k in (100, 20):
    acc_zoom = acc_sorted[-top_k:]
    ranks = np.arange(n_models - top_k, n_models)
    marker = "o-" if top_k <= 20 else "-"

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(ranks, acc_zoom, marker, lw=1.2, ms=5, color="steelblue")
    ax.set_xlabel("Models (rank by increasing mean accuracy)", fontsize=12)
    ax.set_ylabel(r"Mean accuracy $\hat p_m$", fontsize=12)
    ax.set_title(f"MMLU-Pro: mean accuracy, top {top_k} models", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"accuracy_sorted_mmlu-pro_top{top_k}.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print(f"Saved: accuracy_sorted_mmlu-pro_top{top_k}.png")

# ----------------------------------------------------------------------------
# Plot 2: mean accuracy vs. release date + best-so-far line
# ----------------------------------------------------------------------------
dft = df.sort_values("created_date").reset_index(drop=True)
best_so_far = dft["acc"].cummax()

fig, ax = plt.subplots(figsize=(12, 6))
ax.scatter(dft["created_date"], dft["acc"], s=8, alpha=0.35, color="steelblue",
           zorder=2, label=f"Models (n={n_models})")
ax.plot(dft["created_date"], best_so_far, color="darkred", lw=2, zorder=3,
        label="Best mean accuracy so far")
ax.set_xlabel("Release date", fontsize=12)
ax.set_ylabel(r"Mean accuracy $\hat p_m$", fontsize=12)
ax.set_title("MMLU-Pro: mean accuracy over time", fontsize=14)
ax.legend(fontsize=10, loc="upper left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
fig.autofmt_xdate(rotation=30)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "accuracy_over_time_mmlu-pro.png", dpi=150,
            bbox_inches="tight")
plt.close()
print("Saved: accuracy_over_time_mmlu-pro.png")
