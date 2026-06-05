"""Persistent-failure overlap test (unconditional Bernoulli null) for MMLU-Pro.

For each target model m with |R_m| > 0:

  reference bucket  R_m = { m' != m : p_m - eps_m <= p_m' <= p_m },
                    eps_m = 1.96 * sqrt(p_m (1-p_m) / n)
  reference profile p_i = ( sum_{r in R_m} s_i^(r) + 1/2 ) / ( |R_m| + 1 )   (alpha=1/2)
  hardness weight   q_i = 1 - p_i
  observed stat     T_obs = sum_i (1 - s_i^(m)) q_i

Null: s_i^(m) ~ Bernoulli(p_i) independently (NO conditioning on S_m).
MC:   draw B sets, T_b = sum_i (1 - Z_i) q_i with Z_i ~ Bernoulli(p_i).
pval: (1 + #{ T_b >= T_obs }) / (B + 1).   One-sided, upper tail.

A small p-value is evidence of a persistent hard subset: the model's failures
concentrate on locally hard questions more than the null predicts. By
complementarity (T_solve + T_fail = sum_i q_i) this is the lower tail of the
solve statistic, so z_fail = -z_solve.

Also reports a closed-form normal-approx p-value as a cross-check:
  mu = sum_i (1-p_i) q_i = sum_i q_i^2,  var = sum_i p_i (1-p_i) q_i^2,
  z = (T_obs - mu)/sqrt(var).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from math import erfc, sqrt

DATA_PATH = Path("data/processed/mmlu-pro/M1.csv")
OUT_PATH = Path("fail_test_all.csv")
META_COLS = ["model", "created_date", "sha"]
ALPHA = 0.5
Z = 1.96
B = 10_000
SEED = 0
CHUNK = 1_000  # MC draws per batch

# ----------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
q_cols = [c for c in df.columns if c not in META_COLS]
S = df[q_cols].to_numpy().astype(np.float32)            # (n_models, n_questions)
models = df["model"].to_numpy()
n_models, n = S.shape
acc = S.mean(axis=1)
eps = Z * np.sqrt(acc * (1.0 - acc) / n)

model_order = np.argsort(acc, kind="stable")           # increasing accuracy (all)

rng = np.random.default_rng(SEED)


def normal_sf(z):
    """Upper-tail standard normal survival function 1 - Phi(z)."""
    return 0.5 * erfc(z / sqrt(2.0))


# ----------------------------------------------------------------------------
# Run test per eligible top-100 model
# ----------------------------------------------------------------------------
rows = []
for rank, m in enumerate(model_order):                 # rank 0 = lowest accuracy
    lo = acc[m] - eps[m]
    mask = (acc <= acc[m]) & (acc >= lo)
    mask[m] = False
    k = int(mask.sum())
    if k == 0:
        continue                                        # skip empty bucket

    p = (S[mask].sum(axis=0) + ALPHA) / (k + 2 * ALPHA)  # (n,) reference profile
    q = 1.0 - p
    s_m = S[m]
    S_m = int(s_m.sum())
    T_obs = float((1.0 - s_m) @ q)                      # persistent-failure stat

    # Monte Carlo: independent Bernoulli draws, chunked over B
    ge = 0
    for start in range(0, B, CHUNK):
        b = min(CHUNK, B - start)
        Zc = (rng.random((b, n), dtype=np.float32) < p).astype(np.float32)
        Tb = (1.0 - Zc) @ q                             # (b,) failure overlap
        ge += int((Tb >= T_obs).sum())
    pval = (1 + ge) / (B + 1)
    pval_sd = sqrt(pval * (1 - pval) / B)               # MC standard deviation

    # Normal-approx cross-check
    mu = float((1.0 - p) @ q)                           # = sum q_i^2
    var = float((p * (1.0 - p)) @ (q * q))
    z = (T_obs - mu) / sqrt(var)
    pval_normal = normal_sf(z)

    rows.append(dict(model=models[m], rank=rank, acc=acc[m], bucket_size=k,
                     S_m=S_m, T_obs=T_obs, mu_null=mu, z=z,
                     pval_fail=pval, pval_sd=pval_sd, pval_normal=pval_normal))

out = pd.DataFrame(rows).sort_values("rank", ascending=False).reset_index(drop=True)
out.to_csv(OUT_PATH, index=False)

pd.set_option("display.width", 180, "display.max_rows", None)
print(f"Eligible models (|R_m|>0): {len(out)} / {n_models}")
print(f"B = {B} MC draws; smallest reportable p-value = {1/(B+1):.2e}\n")
print(f"Saved: {OUT_PATH}")
print(f"Significant at 0.05 (MC): {(out['pval_fail'] < 0.05).sum()} / {len(out)}")

# ----------------------------------------------------------------------------
# Plot: fail-test p-value per model (vs. rank)
# ----------------------------------------------------------------------------
FIG_DIR = Path("report/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
floor = 1.0 / (B + 1)
pv = out["pval_fail"].clip(lower=floor)                # show floored draws at floor
sig = out["pval_fail"] < 0.05

fig, ax = plt.subplots(figsize=(13, 5))
ax.scatter(out.loc[~sig, "rank"], pv[~sig], s=12, color="steelblue",
           alpha=0.6, label="not significant", zorder=3)
ax.scatter(out.loc[sig, "rank"], pv[sig], s=12, color="crimson",
           alpha=0.6, label="$p<0.05$", zorder=3)
ax.axhline(0.05, color="gray", ls="--", lw=1, label="0.05 level")
ax.axhline(floor, color="lightgray", ls=":", lw=1, label="MC floor $1/(B+1)$")
ax.set_yscale("log")
ax.set_xlabel("Model rank (by increasing mean accuracy)", fontsize=12)
ax.set_ylabel(r"Fail-test $p$-value", fontsize=12)
ax.set_title(f"MMLU-Pro: persistent-failure overlap $p$-value, all eligible "
             f"models ($B={B}$)", fontsize=13)
ax.legend(fontsize=9, loc="center left")
ax.grid(True, alpha=0.3)
ax.margins(x=0.01)
plt.tight_layout()
plt.savefig(FIG_DIR / "fail_test_pval_all.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: fail_test_pval_all.png")
