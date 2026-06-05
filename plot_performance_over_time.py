"""Plot model performance (accuracy) vs release date for MMLU-Pro."""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from pathlib import Path

DATA_PATH = Path("data/processed/mmlu-pro/M1.csv")
META_COLS = ["model", "created_date", "sha"]

# Load
df = pd.read_csv(DATA_PATH)
q_cols = [c for c in df.columns if c not in META_COLS]
df["acc"] = df[q_cols].mean(axis=1)
df["created_date"] = pd.to_datetime(df["created_date"], utc=True)
df = df.sort_values("created_date").reset_index(drop=True)

print(f"{len(df)} models, {len(q_cols)} questions")
print(f"Date range: {df['created_date'].min().date()} → {df['created_date'].max().date()}")
print(f"Accuracy range: {df['acc'].min():.3f} → {df['acc'].max():.3f}")

# Plot
fig, ax = plt.subplots(figsize=(12, 6))

ax.scatter(df["created_date"], df["acc"] * 100, s=6, alpha=0.35, color="steelblue",
           zorder=2, label=f"All models (n={len(df)})")

# SOTA envelope
best_so_far = df["acc"].cummax()
ax.plot(df["created_date"], best_so_far * 100, color="darkred", lw=2, zorder=3,
        label="SOTA (best so far)")

# Rolling median (window ~50 models)
rolling_med = df["acc"].rolling(50, center=True).median()
ax.plot(df["created_date"], rolling_med * 100, color="navy", lw=1.5, alpha=0.8,
        zorder=3, label="Rolling median (50)")

ax.set_xlabel("Release date", fontsize=12)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_title("MMLU-Pro: Model Performance Over Time", fontsize=14)
ax.legend(fontsize=10, loc="lower right")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator())
fig.autofmt_xdate(rotation=30)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 100)

plt.tight_layout()
plt.savefig("performance_over_time_mmlu-pro.png", dpi=150, bbox_inches="tight")
plt.savefig("performance_over_time_mmlu-pro.pdf", bbox_inches="tight")
plt.close()
print("Saved: performance_over_time_mmlu-pro.png / .pdf")
