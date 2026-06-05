"""
Persistence-based saturation visualization.

For each question, compute its persistence = number of SOTA models that fail it.
For each SOTA model, its failure set is colored by persistence:
  - dark red   = failed by ALL SOTA models  (stuck, hard)
  - mid orange = failed by most
  - yellow     = failed by few
  - light blue = failed only by this model  (unique, potentially solvable)

One clean stacked bar per SOTA model.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
    df_s = df.sort_values("created_date").reset_index(drop=True)
    best, rows = -1, []
    for _, r in df_s.iterrows():
        if r["acc"] > best:
            best = r["acc"]
            rows.append(r)
    return rows


def make_label(row):
    name = row["model"].split("__")[-1]
    # shorten known long names
    name = name.replace("Meta-Llama-3-70B-Instruct", "LLaMA-3-70B")
    name = name.replace("Qwen2-72B-Instruct", "Qwen2-72B-IT")
    name = name.replace("calme-2.4-rys-78b", "calme-2.4")
    name = name.replace("CalmeRys-78B-Orpo-v0.1", "CalmeRys")
    name = name.replace("calme-3.1-instruct-78b", "calme-3.1")
    name = name.replace("calme-3.2-instruct-78b", "calme-3.2")
    name = name.replace("Phi-3-mini-4k-instruct", "Phi-3-mini")
    name = name.replace("calme-2.1-qwen2-72b", "calme-2.1")
    name = name.replace("calme-2.2-qwen2-72b", "calme-2.2")
    return f"{name}\nacc={row['acc']:.3f}\n{str(row['created_date'])[:7]}"


def plot_persistence(ds_name, sota_rows, q_cols, out_dir):
    N = len(q_cols)
    K = len(sota_rows)

    # --- compute per-question persistence (how many SOTA models fail it) ---
    fail_mat = np.stack([(r[q_cols].values == 0).astype(np.int8) for r in sota_rows])
    # shape: (K, N)
    persistence = fail_mat.sum(axis=0)   # (N,)  values in {0,1,...,K}

    # --- build stacked bars ---
    # For each SOTA model k, count how many of its failures have persistence = p
    # Persistence levels: 1, 2, ..., K  (0 = model got it right, not in bar)
    counts = np.zeros((K, K), dtype=int)   # counts[k, p-1] = # failures of model k with persistence p
    for k in range(K):
        for p in range(1, K + 1):
            counts[k, p - 1] = int(((fail_mat[k] == 1) & (persistence == p)).sum())

    # --- colors: persistence 1 = light blue (unique), K = dark red (universal) ---
    cmap = plt.cm.RdYlBu_r
    colors = [cmap(0.1 + 0.85 * (p - 1) / max(K - 1, 1)) for p in range(1, K + 1)]

    labels = [make_label(r) for r in sota_rows]
    x      = np.arange(K)

    fig, ax = plt.subplots(figsize=(max(10, K * 1.4), 6))

    bottoms = np.zeros(K)
    bars_list = []
    for p in range(1, K + 1):
        vals = counts[:, p - 1] / N * 100
        b = ax.bar(x, vals, bottom=bottoms, color=colors[p - 1],
                   width=0.65, edgecolor="white", linewidth=0.4)
        bars_list.append(b)
        bottoms += vals

    # total failure rate line
    total_fail_pct = fail_mat.sum(axis=1) / N * 100
    ax.plot(x, total_fail_pct, "ko-", ms=5, lw=1.5, zorder=5, label="Total failure rate")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("% of all questions", fontsize=11)
    ax.set_title(
        f"Failure persistence across SOTA models — {ds_name}\n"
        "Color = how many SOTA models fail that question  "
        "(dark red = all SOTA fail it = hard core;  light blue = only this model fails it = solvable)",
        fontsize=10
    )

    # legend for persistence levels (show a few representative)
    legend_patches = []
    show_levels = sorted(set([1, 2, K // 2, K - 1, K]) & set(range(1, K + 1)))
    for p in show_levels:
        label = ("1 model  (unique)" if p == 1
                 else f"all {K}  (hard core)" if p == K
                 else f"{p} models")
        legend_patches.append(mpatches.Patch(color=colors[p - 1], label=f"Failed by {label}"))
    legend_patches.append(
        plt.Line2D([0], [0], color="black", marker="o", ms=5, lw=1.5, label="Total failure rate")
    )
    ax.legend(handles=legend_patches, fontsize=8, loc="upper right",
              title="Persistence", title_fontsize=8)

    ax.set_ylim(0, max(total_fail_pct) * 1.12)
    plt.tight_layout()
    out = out_dir / f"sat_persistence_{ds_name.replace('+', 'plus')}"
    plt.savefig(f"{out}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"→ {out.name}.png")

    # --- print summary table ---
    print(f"\n{ds_name} — failure persistence breakdown (% of all questions)")
    header = f"{'Model':<28} {'acc':>6}  " + \
             "  ".join(f"p={p:>2}" for p in range(1, K + 1)) + "  total_fail%"
    print(header)
    for k, row in enumerate(sota_rows):
        name = make_label(row).split("\n")[0]
        vals = "  ".join(f"{counts[k, p-1]/N*100:>5.1f}" for p in range(1, K + 1))
        print(f"{name:<28} {row['acc']:>6.3f}  {vals}  {total_fail_pct[k]:>6.1f}")


if __name__ == "__main__":
    for ds_name, path in {
        "mmlu-pro": DATA_DIR / "mmlu-pro" / "M1.csv",
        "bbh+":     DATA_DIR / "bbh+gpqa+ifeval+math+musr" / "M1.csv",
    }.items():
        df, q_cols = load(path)
        sota_rows  = sota_trajectory(df, q_cols)
        print(f"\n=== {ds_name}: {len(sota_rows)} SOTA models ===")
        plot_persistence(ds_name, sota_rows, q_cols, OUT_DIR)
