"""Two side-by-side heatmaps over the (question, model) grid for MMLU-Pro.

Columns = models sorted by increasing mean accuracy.
Rows    = questions sorted by increasing mean correctness across all models.

Heatmap 1: binary s_i^(m) -- did model m solve question q.
Heatmap 2: smoothed local reference profile p_i^(R_m) -- average correctness on
           question q of the models in the reference bucket R_m of model m.

Reference bucket (see report.tex):
    R_m = { m' != m : p_m' <= p_m and p_m' in [p_m - eps_m, p_m + eps_m] }
with eps_m = 1.96 * sqrt(p_m (1 - p_m) / n). Since p_m' <= p_m, only the lower
bound binds. The smoothed profile uses alpha = 1/2:
    p_i^(R_m) = (sum_{r in R_m} s_i^(r) + alpha) / (|R_m| + 2 alpha).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_PATH = Path("data/processed/mmlu-pro/M1.csv")
FIG_DIR = Path("report/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
META_COLS = ["model", "created_date", "sha"]
ALPHA = 0.5
Z = 1.96

# ----------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
q_cols = [c for c in df.columns if c not in META_COLS]
S = df[q_cols].to_numpy().astype(np.float32)  # (n_models, n_questions), binary
n_models, n_questions = S.shape
n = n_questions

acc = S.mean(axis=1)  # per-model accuracy p_m
print(f"{n_models} models, {n_questions} questions")
print(f"Accuracy range: {acc.min():.3f} -> {acc.max():.3f}")

# ----------------------------------------------------------------------------
# Orderings
# ----------------------------------------------------------------------------
model_order = np.argsort(acc, kind="stable")            # increasing accuracy
q_mean = S.mean(axis=0)                                  # per-question correctness
question_order = np.argsort(q_mean, kind="stable")      # increasing correctness

# ----------------------------------------------------------------------------
# Reference-bucket profile per model
# ----------------------------------------------------------------------------
eps = Z * np.sqrt(acc * (1.0 - acc) / n)                 # band half-width per model
ref_profile = np.empty((n_models, n_questions), dtype=np.float32)   # alpha = 1/2
ref_profile0 = np.empty((n_models, n_questions), dtype=np.float32)  # alpha = 0
bucket_sizes = np.empty(n_models, dtype=int)

for m in range(n_models):
    lo = acc[m] - eps[m]
    mask = (acc <= acc[m]) & (acc >= lo)
    mask[m] = False                                      # exclude target itself
    k = int(mask.sum())
    bucket_sizes[m] = k
    if k > 0:
        col_sum = S[mask].sum(axis=0)
        ref_profile0[m] = col_sum / k                    # raw mean, no smoothing
    else:
        col_sum = np.zeros(n_questions, dtype=np.float32)
        ref_profile0[m] = np.nan                         # undefined without smoothing
    ref_profile[m] = (col_sum + ALPHA) / (k + 2 * ALPHA)

print(f"Reference bucket size: min={bucket_sizes.min()}, "
      f"median={int(np.median(bucket_sizes))}, max={bucket_sizes.max()}")

# ----------------------------------------------------------------------------
# Reorder: rows = questions (increasing), cols = models (increasing accuracy)
# ----------------------------------------------------------------------------
H1 = S[np.ix_(model_order, question_order)].T           # (n_questions, n_models)
H2 = ref_profile[np.ix_(model_order, question_order)].T
H2_0 = ref_profile0[np.ix_(model_order, question_order)].T   # alpha = 0

# Drop models with empty reference bucket (|R_m| = 0)
nz = bucket_sizes[model_order] > 0                       # mask over ordered cols
H1nz = H1[:, nz]
H2nz = H2[:, nz]
n_nz = int(nz.sum())
print(f"Models with |R_m| > 0: {n_nz} / {n_models}")


# ----------------------------------------------------------------------------
# Plotting helper
# ----------------------------------------------------------------------------
def plot_heatmaps(H1m, H2m, xlabel, suptitle, fname):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=True)

    im0 = axes[0].imshow(H1m, aspect="auto", origin="lower",
                         vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("Binary correctness  $s_i^{(m)}$", fontsize=13)

    im1 = axes[1].imshow(H2m, aspect="auto", origin="lower",
                         vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title(r"Reference profile  $\hat p_i^{(R_m)}$", fontsize=13)

    for ax in axes:
        ax.set_xlabel(xlabel, fontsize=11)
    axes[0].set_ylabel("Questions (increasing mean correctness)", fontsize=11)

    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle(suptitle, fontsize=15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close()


# All models
plot_heatmaps(
    H1, H2, "Models (increasing mean accuracy)",
    "MMLU-Pro: question-level correctness vs. local reference profile",
    "heatmaps_mmlu-pro.png")

# Nonzero-bucket models only
plot_heatmaps(
    H1nz, H2nz, f"Models with $|R_m|>0$ (increasing mean accuracy), n={n_nz}",
    "MMLU-Pro: nonempty-bucket models -- correctness vs. local reference profile",
    "heatmaps_mmlu-pro_nonzero.png")

# Zooms: last TOP_K models (highest accuracy) -- slice columns, no recompute
for top_k, tag in [(100, "top100"), (20, "top20")]:
    plot_heatmaps(
        H1[:, -top_k:], H2[:, -top_k:],
        f"Top {top_k} models (increasing mean accuracy)",
        f"MMLU-Pro: top {top_k} models -- correctness vs. local reference "
        "profile",
        f"heatmaps_mmlu-pro_{tag}.png")
    plot_heatmaps(
        H1nz[:, -top_k:], H2nz[:, -top_k:],
        f"Top {top_k} models with $|R_m|>0$ (increasing mean accuracy)",
        f"MMLU-Pro: top {top_k} nonempty-bucket models -- correctness vs. "
        "local reference profile",
        f"heatmaps_mmlu-pro_nonzero_{tag}.png")

# ----------------------------------------------------------------------------
# Unsmoothed reference profile (alpha = 0): all / top100 / top20
# Empty-bucket models are NaN (shown blank).
# ----------------------------------------------------------------------------
plot_heatmaps(
    H1, H2_0, "Models (increasing mean accuracy)",
    r"MMLU-Pro: correctness vs. local reference profile ($\alpha=0$)",
    "heatmaps_mmlu-pro_alpha0.png")
for top_k, tag in [(100, "top100"), (20, "top20")]:
    plot_heatmaps(
        H1[:, -top_k:], H2_0[:, -top_k:],
        f"Top {top_k} models (increasing mean accuracy)",
        f"MMLU-Pro: top {top_k} models -- correctness vs. local reference "
        r"profile ($\alpha=0$)",
        f"heatmaps_mmlu-pro_alpha0_{tag}.png")

# ----------------------------------------------------------------------------
# Reference-bucket size per model (models in increasing accuracy)
# ----------------------------------------------------------------------------
sizes_sorted = bucket_sizes[model_order]
acc_sorted = acc[model_order]                            # mean accuracy, increasing
ranks = np.arange(n_models)                              # rank by increasing acc

XLABEL = {"acc": r"Mean accuracy $\hat p_m$",
          "rank": "Models (rank by increasing mean accuracy)"}


def plot_bucket(top_k, tag):
    """Bucket sizes for the top `top_k` models (or all). One PNG per x-axis."""
    sl = slice(n_models - top_k, n_models) if top_k else slice(None)
    sizes = sizes_sorted[sl]
    xvals = {"acc": acc_sorted[sl], "rank": ranks[sl]}
    title = (f"MMLU-Pro: reference-bucket size, top {top_k} models" if top_k
             else "MMLU-Pro: reference-bucket size per model")

    for xmode, x in xvals.items():
        fig, ax = plt.subplots(figsize=(10, 5) if top_k else (12, 5))
        ax.plot(x, sizes, lw=1.0, color="steelblue")
        ax.fill_between(x, sizes, alpha=0.25, color="steelblue")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel(XLABEL[xmode], fontsize=12)
        ax.set_ylabel(r"Reference-bucket size $|R_m|$", fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.margins(x=0 if not top_k else 0.01)
        plt.tight_layout()
        name = f"bucket_sizes_mmlu-pro{('_' + tag) if tag else ''}_{xmode}.png"
        plt.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
        plt.close()


plot_bucket(None, "")
plot_bucket(100, "top100")
plot_bucket(20, "top20")
