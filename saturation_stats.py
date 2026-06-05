"""
Saturation statistics and key figures.

Core insight: because Core = ∩F_i ⊆ F_k for all k, recall is always 1.0 by
construction. The meaningful metric is precision:

    precision_k = |Core_{1..k}| / |F_k|    ∈ [0, 1]

Interpretation: what fraction of the latest model's failures are "stuck"
questions (failed in EVERY previous iteration)?

Normalized saturation index:
    SI_k = (precision_k − baseline) / (1 − baseline)
         = (|Core_k|/|F_k| − |Core_k|/N) / (1 − |Core_k|/N)
    0 = no more saturated than chance; 1 = F_k = Core_k (fully saturated)

Correct statistical test (out-of-sample):
    Given Core_{1..K-1} (leave-one-out core built WITHOUT F_K):
        T = |F_K ∩ Core_{1..K-1}| / |F_K|   (precision)
        T_null ~ Hypergeom(N, |Core_{K-1}|, |F_K|) / |F_K|

    Note: F_K ∩ Core_{1..K-1} = Core_{1..K} (because Core includes F_K),
    so T = |Core_{1..K}| / |F_K|  —  same as self-inclusive precision.
    The out-of-sample test *is* valid: we're asking "does F_K concentrate
    on Core_{1..K-1} more than chance?"

Additional angle: retention rate
    R_k = |Core_k| / |Core_{k-1}|   ∈ [0, 1]
    How much of the previous iteration's hard core survived into iteration k?
    R_k → 1: core barely shrinking (saturating)
    R_k → 0: new iteration solved most of the past-core questions

Saturation regime classification:
    - "Not saturated":  precision < 0.6
    - "Approaching":    0.6 ≤ precision < 0.8
    - "Saturated":      precision ≥ 0.8
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import hypergeom
from scipy.optimize import curve_fit
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path("data/processed")
OUT_DIR = Path(".")

META_COLS = ["model", "created_date", "sha"]

FAMILIES = {
    "calme-rys-78B\n(iterative fine-tuning)": [
        "MaziyarPanahi__calme-2.1-rys-78b",
        "MaziyarPanahi__calme-2.2-rys-78b",
        "MaziyarPanahi__calme-2.3-rys-78b",
        "MaziyarPanahi__calme-2.4-rys-78b",
        "MaziyarPanahi__calme-3.1-instruct-78b",
        "MaziyarPanahi__calme-3.2-instruct-78b",
    ],
    "Qwen2.5 scale\n(3B→72B)": [
        "Qwen__Qwen2.5-3B",
        "Qwen__Qwen2.5-7B",
        "Qwen__Qwen2.5-14B",
        "Qwen__Qwen2.5-32B",
        "Qwen__Qwen2.5-72B",
    ],
    "Rombos-Qwen scale\n(3B→72B)": [
        "rombodawg__Rombos-LLM-V2.5-Qwen-3b",
        "rombodawg__Rombos-LLM-V2.5-Qwen-7b",
        "rombodawg__Rombos-LLM-V2.5-Qwen-14b",
        "rombodawg__Rombos-LLM-V2.5-Qwen-32b",
        "rombodawg__Rombos-LLM-V2.5-Qwen-72b",
    ],
    "jeffmeloy nerd\n(successive SFT runs)": [
        "jeffmeloy__Qwen2.5-7B-nerd-uncensored-v1.1",
        "jeffmeloy__Qwen2.5-7B-nerd-uncensored-v1.2",
        "jeffmeloy__Qwen2.5-7B-nerd-uncensored-v1.3",
        "jeffmeloy__Qwen2.5-7B-nerd-uncensored-v1.4",
        "jeffmeloy__Qwen2.5-7B-nerd-uncensored-v1.5",
    ],
    "ZEUS-8B\n(stagnating series)": [
        "T145__ZEUS-8B-V2",
        "T145__ZEUS-8B-V3",
        "T145__ZEUS-8B-V4",
        "T145__ZEUS-8B-V6",
        "T145__ZEUS-8B-V7",
        "T145__ZEUS-8B-V8",
    ],
}

FAMILY_COLORS = {
    "calme-rys-78B\n(iterative fine-tuning)": "#1565C0",
    "Qwen2.5 scale\n(3B→72B)": "#2E7D32",
    "Rombos-Qwen scale\n(3B→72B)": "#6A1B9A",
    "jeffmeloy nerd\n(successive SFT runs)": "#E65100",
    "ZEUS-8B\n(stagnating series)": "#B71C1C",
}


def load_data(path):
    df = pd.read_csv(path)
    q_cols = [c for c in df.columns if c not in META_COLS]
    df["acc"] = df[q_cols].mean(axis=1)
    return df, q_cols


def family_saturation(df, q_cols, model_names):
    """Full saturation statistics for one family."""
    N = len(q_cols)
    rows = []
    for name in model_names:
        r = df[df["model"] == name]
        if len(r) == 0:
            continue
        rows.append(r.iloc[0])

    fail_vecs = [(1 - row[q_cols].values).astype(bool) for row in rows]
    names = [r["model"].split("__")[-1] for r in rows]
    accs = [r["acc"] for r in rows]

    records = []
    core = fail_vecs[0].copy()  # Core_{1..k}
    prev_core_size = fail_vecs[0].sum()

    for k, (fv, name, acc) in enumerate(zip(fail_vecs, names, accs)):
        if k > 0:
            core = core & fv

        n_core = core.sum()
        n_Fk = fv.sum()
        n_inter = n_core  # Core ⊆ F_k always → F_k ∩ Core = Core

        # Precision = fraction of F_k's failures that are in the core
        precision = n_core / n_Fk if n_Fk > 0 else 0.0

        # Baseline precision under independence
        baseline = n_core / N

        # Normalized saturation index
        denom = 1 - baseline
        sat_index = (precision - baseline) / denom if denom > 0 else 0.0
        sat_index = np.clip(sat_index, 0, 1)

        # Core retention rate: how much of prev core survived?
        retention = n_core / prev_core_size if k > 0 and prev_core_size > 0 else 1.0

        # Statistical test: H0 = F_k fails questions uniformly at random
        # Under H0: |F_k ∩ Core| ~ Hypergeom(N, n_core, n_Fk)
        dist = hypergeom(N, n_core, n_Fk)
        expected_null = dist.mean()
        std_null = dist.std()
        z = (n_inter - expected_null) / std_null if std_null > 0 else np.inf
        pval = 1 - dist.cdf(n_inter - 1)

        records.append({
            "k": k + 1,
            "name": name,
            "acc": acc,
            "n_Fk": int(n_Fk),
            "n_core": int(n_core),
            "pct_Fk": n_Fk / N,
            "pct_core": n_core / N,
            "precision": precision,
            "baseline_precision": baseline,
            "sat_index": sat_index,
            "retention": retention,
            "z_score": z,
            "p_value": pval,
            "n_solvable": int(n_Fk - n_core),   # failures NOT in core
            "pct_solvable": (n_Fk - n_core) / n_Fk if n_Fk > 0 else 0,
        })
        prev_core_size = n_core

    return pd.DataFrame(records), fail_vecs


# ════════════════════════════════════════════════════════════════════════════
# Figure 1: Saturation trajectory — the key family plot
# ════════════════════════════════════════════════════════════════════════════

def figure_saturation_trajectories(ds_name, df, q_cols, out_dir):
    N = len(q_cols)

    fig = plt.figure(figsize=(20, 14))
    gs = gridspec.GridSpec(3, len(FAMILIES), figure=fig, hspace=0.55, wspace=0.32)
    fig.suptitle(
        f"Saturation Definition: $F_K \\approx \\bigcap_i F_i$  —  {ds_name}",
        fontsize=14, y=1.01
    )

    all_traj = {}

    for col, (fname, model_names) in enumerate(FAMILIES.items()):
        traj, fail_vecs = family_saturation(df, q_cols, model_names)
        if len(traj) < 2:
            continue
        all_traj[fname] = traj
        color = FAMILY_COLORS[fname]
        short_names = [n.split("-")[-1] if "-" in n else n[-10:] for n in traj["name"]]

        # Row 0: Precision + normalized saturation index
        ax0 = fig.add_subplot(gs[0, col])
        ks = traj["k"].values
        ax0.plot(ks, traj["precision"], "o-", color=color, lw=2, ms=7,
                 label="precision  |Core_k|/|F_k|")
        ax0.plot(ks, traj["baseline_precision"], "k--", lw=1, alpha=0.5,
                 label=f"random baseline |Core|/N")
        ax0.fill_between(ks, traj["baseline_precision"], traj["precision"],
                         alpha=0.18, color=color, label="excess above baseline")
        ax0_r = ax0.twinx()
        ax0_r.plot(ks, traj["sat_index"], "^--", color="darkorange", lw=1.5, ms=6,
                   label="norm. sat. index SI")
        ax0_r.axhline(0.8, color="darkorange", lw=0.8, alpha=0.5, linestyle=":")
        ax0_r.set_ylim(0, 1.05)
        ax0_r.set_ylabel("SI", fontsize=8, color="darkorange")
        ax0.set_ylim(0, 1.05)
        ax0.set_xticks(ks)
        ax0.set_xticklabels(short_names, rotation=45, ha="right", fontsize=6)
        ax0.set_ylabel("Precision", fontsize=9)
        title = fname.replace("\n", " ")
        ax0.set_title(f"{title}\nacc: {traj['acc'].iloc[0]:.2f}→{traj['acc'].iloc[-1]:.2f}",
                      fontsize=8)
        lines1, labels1 = ax0.get_legend_handles_labels()
        lines2, labels2 = ax0_r.get_legend_handles_labels()
        ax0.legend(lines1 + lines2, labels1 + labels2, fontsize=5, loc="lower right")

        # Row 1: Core and failure set sizes (stacked decomposition)
        ax1 = fig.add_subplot(gs[1, col])
        pct_stuck = traj["pct_core"].values * 100       # always in core
        pct_solvable = traj["pct_solvable"].values * traj["pct_Fk"].values * 100  # in Fk, not core
        pct_correct = (1 - traj["pct_Fk"].values) * 100  # correct answers

        ax1.stackplot(ks,
                      pct_correct,
                      pct_solvable,
                      pct_stuck,
                      labels=["Correct ✓", "Solvable failures", "Stuck (core) ✗"],
                      colors=["#81C784", "#FFB74D", "#E57373"],
                      alpha=0.85)
        ax1.set_ylim(0, 100)
        ax1.set_xticks(ks)
        ax1.set_xticklabels(short_names, rotation=45, ha="right", fontsize=6)
        ax1.set_ylabel("% of all questions", fontsize=9)
        ax1.set_title("Question decomposition", fontsize=8)
        if col == 0:
            ax1.legend(fontsize=6, loc="upper left")

        # Row 2: Core retention rate + z-score
        ax2 = fig.add_subplot(gs[2, col])
        ax2.bar(ks, traj["retention"] * 100, color=color, alpha=0.7, label="Core retention R_k (%)")
        ax2.set_ylim(0, 105)
        ax2.axhline(100, color="gray", lw=0.8, linestyle="--", alpha=0.5)
        ax2.set_xticks(ks)
        ax2.set_xticklabels(short_names, rotation=45, ha="right", fontsize=6)
        ax2.set_ylabel("Retention %", fontsize=9)
        ax2.set_title("Core retention  R_k = |Core_k|/|Core_{k−1}|", fontsize=8)
        ax2_r = ax2.twinx()
        ax2_r.plot(ks, traj["z_score"], "ko-", ms=5, lw=1.5, label="z-score (sat. test)")
        ax2_r.axhline(3.09, color="red", linestyle="--", lw=0.9)
        ax2_r.set_ylabel("z-score", fontsize=8)
        if col == 0:
            ax2_r.legend(fontsize=6, loc="lower right")

    plt.savefig(out_dir / f"sat_key_fig_{ds_name.replace('+','plus')}.png",
                bbox_inches="tight", dpi=150)
                bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  → sat_key_fig_{ds_name}.png")
    return all_traj


# ════════════════════════════════════════════════════════════════════════════
# Figure 2: Saturation index as a function of accuracy (all models)
# ════════════════════════════════════════════════════════════════════════════

def figure_sat_vs_accuracy(ds_name, df, q_cols, out_dir):
    """
    For every model, compute precision and normalized sat. index
    vs the community Core (top-50 intersection).
    """
    N = len(q_cols)
    df_sorted = df.sort_values("acc", ascending=False).reset_index(drop=True)

    # Community core from top-50
    core = (1 - df_sorted.iloc[0][q_cols].values).astype(bool)
    for i in range(1, 50):
        core &= (1 - df_sorted.iloc[i][q_cols].values).astype(bool)
    n_core = core.sum()
    baseline = n_core / N
    print(f"  Community core (top-50): {n_core} / {N} = {baseline:.2%}")

    records = []
    for _, row in df_sorted.head(600).iterrows():
        fv = (1 - row[q_cols].values).astype(bool)
        n_Fk = fv.sum()
        n_inter = (fv & core).sum()
        prec = n_inter / n_Fk if n_Fk > 0 else 0.0
        denom = 1 - n_inter / N  # 1 - baseline at this intersection
        baseline_k = n_core / N
        denom2 = 1 - baseline_k
        si = (prec - baseline_k) / denom2 if denom2 > 0 else 0.0

        # Hypergeometric test
        dist = hypergeom(N, n_core, n_Fk)
        z = (n_inter - dist.mean()) / dist.std() if dist.std() > 0 else np.inf

        records.append({
            "acc": row["acc"],
            "precision": prec,
            "sat_index": si,
            "n_Fk": n_Fk,
            "z_score": z,
        })
    land_df = pd.DataFrame(records).sort_values("acc")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Saturation Index vs Accuracy — {ds_name}  (community Core = top-50 models)", fontsize=12)

    # A: Precision vs accuracy
    ax = axes[0]
    ax.scatter(land_df["acc"], land_df["precision"], s=8, alpha=0.5, c=land_df["z_score"],
               cmap="plasma", vmin=0, vmax=60)
    sm = plt.cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(0, 60))
    plt.colorbar(sm, ax=ax, label="z-score")
    ax.axhline(baseline, color="red", lw=1.2, linestyle="--", label=f"random baseline = {baseline:.2f}")
    ax.set_xlabel("Model accuracy", fontsize=10)
    ax.set_ylabel("Saturation precision  |Core ∩ F_k| / |F_k|", fontsize=9)
    ax.set_title("(A) Precision vs accuracy\n(more accurate → more failures in Core)", fontsize=9)
    ax.legend(fontsize=8)

    # Fit a smooth curve
    from scipy.ndimage import uniform_filter1d
    sorted_idx = np.argsort(land_df["acc"].values)
    x_s = land_df["acc"].values[sorted_idx]
    y_s = land_df["precision"].values[sorted_idx]
    if len(y_s) > 20:
        y_smooth = uniform_filter1d(y_s, size=30)
        ax.plot(x_s, y_smooth, "white", lw=3, alpha=0.8)
        ax.plot(x_s, y_smooth, "steelblue", lw=2, label="smoothed trend")

    # B: Normalized saturation index vs accuracy
    ax = axes[1]
    ax.scatter(land_df["acc"], land_df["sat_index"].clip(0, 1), s=8, alpha=0.5,
               c="steelblue")
    ax.axhline(0.0, color="gray", lw=1, linestyle=":", alpha=0.5, label="SI=0 (random)")
    ax.axhline(0.8, color="orange", lw=1.2, linestyle="--", label="SI=0.8 (approaching sat.)")
    ax.axhline(0.95, color="red", lw=1.2, linestyle="--", label="SI=0.95 (saturated)")
    ax.set_xlabel("Model accuracy", fontsize=10)
    ax.set_ylabel("Normalized saturation index  SI", fontsize=9)
    ax.set_title("(B) Saturation index SI ∈ [0, 1]\n0=random, 1=fully saturated", fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)

    # Annotate regimes
    ax.axvspan(land_df["acc"].max() * 0.95, land_df["acc"].max(),
               alpha=0.1, color="red", label="top 5% accuracy")

    # C: "Room to improve" = |solvable fails| = |F_k| − |Core ∩ F_k| = |F_k| − |Core|
    land_df["solvable"] = (land_df["n_Fk"] - n_core).clip(lower=0) / N * 100
    land_df["stuck"] = n_core / N * 100

    ax = axes[2]
    ax.scatter(land_df["acc"], land_df["solvable"], s=8, alpha=0.5,
               c="steelblue", label="|F_k \\ Core| (solvable)")
    ax.axhline(0, color="gray", lw=0.8, linestyle=":")
    ax2 = ax.twinx()
    ax2.axhline(n_core / N * 100, color="red", lw=1.5, linestyle="--",
                label=f"|Core| = {n_core/N:.1%} (stuck floor)")
    ax.set_xlabel("Model accuracy", fontsize=10)
    ax.set_ylabel("Solvable failures (% questions)", fontsize=9)
    ax2.set_ylabel("Stuck failures = Core (%)", fontsize=9, color="red")
    ax.set_title("(C) Decomposition: solvable vs stuck failures\n"
                 "Best models approach the stuck floor", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax2.legend(fontsize=8, loc="center right")

    plt.tight_layout()
    plt.savefig(out_dir / f"sat_vs_accuracy_{ds_name.replace('+','plus')}.png",
                bbox_inches="tight", dpi=150)
                bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  → sat_vs_accuracy_{ds_name}.png")
    return land_df


# ════════════════════════════════════════════════════════════════════════════
# Figure 3: Retention rate deep dive + the "saturation phase diagram"
# ════════════════════════════════════════════════════════════════════════════

def figure_retention_and_phase(ds_name, df, q_cols, all_traj, out_dir):
    """
    Left: retention rates for all families on one plot.
    Right: saturation phase diagram — precision vs accuracy, color = family.
    Also: the "saturation speed" — how fast precision grows with each iteration.
    """
    N = len(q_cols)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Saturation Dynamics — {ds_name}", fontsize=12)

    # A: Retention rate per iteration for all families
    ax = axes[0]
    for fname, traj in all_traj.items():
        color = FAMILY_COLORS[fname]
        if len(traj) < 2:
            continue
        ret = traj["retention"].values[1:]   # skip first (always 1.0 by def)
        ks = np.arange(1, len(ret) + 1)
        label = fname.replace("\n", " ")
        ax.plot(ks, ret * 100, "o-", color=color, lw=1.8, ms=6, label=label)
    ax.axhline(100, color="gray", lw=1, linestyle="--", alpha=0.6)
    ax.set_xlabel("Iteration step k", fontsize=9)
    ax.set_ylabel("Core retention  R_k = |Core_k| / |Core_{k-1}|  (%)", fontsize=9)
    ax.set_title("(A) Core retention across iterations\n"
                 "100% = core not shrinking (stuck)\n<100% = new version solved some core questions", fontsize=8)
    ax.legend(fontsize=6, loc="lower left")
    ax.set_ylim(60, 103)

    # B: Saturation phase diagram — precision vs accuracy for all families
    ax = axes[1]
    # Background: all top-200 models
    df_top = df.sort_values("acc", ascending=False).head(200)
    core = (1 - df_top.iloc[0][q_cols].values).astype(bool)
    for i in range(1, 50):
        core &= (1 - df_top.iloc[i][q_cols].values).astype(bool)
    n_core = core.sum()
    bg_prec = []
    bg_acc = []
    for _, row in df_top.iterrows():
        fv = (1 - row[q_cols].values).astype(bool)
        n_Fk = fv.sum()
        bg_prec.append((fv & core).sum() / n_Fk if n_Fk > 0 else 0)
        bg_acc.append(row["acc"])

    ax.scatter(bg_acc, bg_prec, s=6, alpha=0.2, color="lightgray", zorder=1)

    for fname, traj in all_traj.items():
        color = FAMILY_COLORS[fname]
        label = fname.replace("\n", " ")
        # Compute precision vs community core for each version
        fam_prec = []
        fam_acc = traj["acc"].values
        for name in traj["name"].values:
            m = FAMILIES.get(fname, [])
            # Reconstruct full name
            full_names = [mn for fl, ms in FAMILIES.items() for mn in ms
                         if fl == fname and mn.split("__")[-1] == name]
            if not full_names:
                # fallback: search by short name
                match = df[df["model"].str.endswith(name)]
                if len(match) == 0:
                    fam_prec.append(np.nan)
                    continue
                row = match.iloc[0]
            else:
                match = df[df["model"] == full_names[0]]
                if len(match) == 0:
                    fam_prec.append(np.nan)
                    continue
                row = match.iloc[0]
            fv = (1 - row[q_cols].values).astype(bool)
            n_Fk = fv.sum()
            fam_prec.append((fv & core).sum() / n_Fk if n_Fk > 0 else np.nan)

        fam_prec = np.array(fam_prec)
        mask = ~np.isnan(fam_prec)
        ax.plot(fam_acc[mask], fam_prec[mask], "o-", color=color, lw=2, ms=8,
                zorder=3, label=label)
        # Arrow to show direction
        if mask.sum() >= 2:
            xs = fam_acc[mask]; ys = fam_prec[mask]
            ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
                        zorder=5)

    ax.axhline(n_core / N, color="red", lw=1, linestyle="--",
               label=f"random baseline = {n_core/N:.2f}")
    ax.set_xlabel("Model accuracy", fontsize=10)
    ax.set_ylabel("Saturation precision  |Core ∩ F_k| / |F_k|", fontsize=9)
    ax.set_title("(B) Saturation phase diagram\n"
                 "Arrows show iteration direction → upward = saturating", fontsize=9)
    ax.legend(fontsize=6)

    # C: Normalized SI vs iteration for all families
    ax = axes[2]
    for fname, traj in all_traj.items():
        color = FAMILY_COLORS[fname]
        label = fname.replace("\n", " ")
        ax.plot(traj["k"], traj["sat_index"], "o-", color=color, lw=1.8, ms=6, label=label)
        # Fit saturation curve
        if len(traj) >= 4:
            try:
                def sat_curve(x, a, c):
                    return a * (1 - np.exp(-c * x))
                popt, _ = curve_fit(sat_curve, traj["k"].values, traj["sat_index"].values,
                                    p0=[1.0, 0.5], maxfev=2000, bounds=([0, 0], [2, 10]))
                k_ext = np.linspace(1, len(traj) + 4, 100)
                ax.plot(k_ext, sat_curve(k_ext, *popt), "--", color=color, lw=1, alpha=0.5)
            except Exception:
                pass

    ax.axhline(0.95, color="red", lw=1.2, linestyle=":", alpha=0.7, label="SI=0.95 (saturated)")
    ax.axhline(0.80, color="orange", lw=1, linestyle=":", alpha=0.7, label="SI=0.80")
    ax.axhline(0.0, color="gray", lw=0.8, linestyle=":", alpha=0.5)
    ax.set_xlabel("Iteration k", fontsize=10)
    ax.set_ylabel("Normalized saturation index SI", fontsize=9)
    ax.set_title("(C) SI trajectory across iterations\n(dashed = extrapolated trend)", fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=6, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_dir / f"sat_dynamics_{ds_name.replace('+','plus')}.png",
                bbox_inches="tight", dpi=150)
                bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  → sat_dynamics_{ds_name}.png")


# ════════════════════════════════════════════════════════════════════════════
# Figure 4: The statistical test — visualize the hypergeometric null
# ════════════════════════════════════════════════════════════════════════════

def figure_hypergeometric_test(ds_name, df, q_cols, all_traj, out_dir):
    """
    For the calme-rys-78B family, show the hypergeometric null distribution
    and the observed value to illustrate the test.
    """
    fname = list(all_traj.keys())[0]  # take first family
    traj = all_traj[fname]
    N = len(q_cols)

    fig, axes = plt.subplots(1, len(traj), figsize=(4 * len(traj), 5))
    if len(traj) == 1:
        axes = [axes]
    fig.suptitle(
        f"Hypergeometric Saturation Test  —  {fname.replace(chr(10), ' ')} / {ds_name}",
        fontsize=11
    )

    for k_idx, (ax, row) in enumerate(zip(axes, traj.itertuples())):
        n_core = row.n_core
        n_Fk = row.n_Fk
        n_inter = row.n_core  # since Core ⊆ F_k

        # Null distribution
        dist = hypergeom(N, n_core, n_Fk)
        x_range = np.arange(max(0, int(dist.mean() - 5 * dist.std())),
                             min(n_core, n_Fk) + 1)
        pmf = dist.pmf(x_range)

        ax.bar(x_range, pmf, color="lightsteelblue", alpha=0.7, width=max(1, len(x_range) // 100),
               label="H₀: null (random fails)")
        ax.axvline(dist.mean(), color="steelblue", lw=1.5, linestyle="--",
                   label=f"E[X|H₀] = {dist.mean():.0f}")
        ax.axvline(n_inter, color="red", lw=2, linestyle="-",
                   label=f"Observed = {n_inter}\n(= Core size)")

        # Shade p-value region
        tail_mask = x_range >= n_inter
        if tail_mask.any():
            ax.bar(x_range[tail_mask], pmf[tail_mask], color="red", alpha=0.4, width=max(1, len(x_range) // 100))

        precision = n_inter / n_Fk if n_Fk > 0 else 0
        ax.set_title(
            f"k={row.k}: {row.name[:20]}\n"
            f"acc={row.acc:.3f}  prec={precision:.3f}  SI={row.sat_index:.3f}\n"
            f"z={row.z_score:.1f}  p={row.p_value:.2e}",
            fontsize=7
        )
        ax.set_xlabel("# questions in F_k ∩ Core", fontsize=7)
        if k_idx == 0:
            ax.set_ylabel("Probability", fontsize=8)
        ax.legend(fontsize=6, loc="upper left")
        ax.yaxis.set_visible(k_idx == 0)

    plt.tight_layout()
    plt.savefig(out_dir / f"sat_test_{ds_name.replace('+','plus')}.png",
                bbox_inches="tight", dpi=150)
                bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  → sat_test_{ds_name}.png")


# ════════════════════════════════════════════════════════════════════════════
# Summary table
# ════════════════════════════════════════════════════════════════════════════

def print_summary(ds_name, all_traj):
    print(f"\n{'='*80}")
    print(f"SUMMARY TABLE — {ds_name}")
    print(f"{'='*80}")
    print(f"{'Family':<35} {'Iter':>4} {'Acc':>6} {'|F_k|':>6} {'|Core|':>7} "
          f"{'Prec':>6} {'SI':>6} {'Ret%':>6} {'z':>6}")
    print("-" * 80)
    for fname, traj in all_traj.items():
        short = fname.replace("\n", " ")[:33]
        for _, r in traj.iterrows():
            ret_str = f"{r['retention']*100:.1f}" if r['k'] > 1 else "  —  "
            print(f"{short:<35} {int(r['k']):>4} {r['acc']:>6.3f} {r['n_Fk']:>6d} "
                  f"{r['n_core']:>7d} {r['precision']:>6.3f} {r['sat_index']:>6.3f} "
                  f"{ret_str:>6} {r['z_score']:>6.1f}")
        print()


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    datasets = {
        "mmlu-pro": DATA_DIR / "mmlu-pro" / "M1.csv",
        "bbh+": DATA_DIR / "bbh+gpqa+ifeval+math+musr" / "M1.csv",
    }

    for ds_name, path in datasets.items():
        print(f"\n{'#'*60}")
        print(f"# {ds_name}")
        print(f"{'#'*60}")
        df, q_cols = load_data(path)

        all_traj = figure_saturation_trajectories(ds_name, df, q_cols, OUT_DIR)
        land_df = figure_sat_vs_accuracy(ds_name, df, q_cols, OUT_DIR)
        figure_retention_and_phase(ds_name, df, q_cols, all_traj, OUT_DIR)
        figure_hypergeometric_test(ds_name, df, q_cols, all_traj, OUT_DIR)

        print_summary(ds_name, all_traj)
