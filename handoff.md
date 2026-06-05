# Saturation Study — Handoff / Continuation Guide

This document describes everything in the `saturation_study/` folder: the research
question, the statistical method, every script, the data, the outputs, the key
results so far, and concrete next steps. It is meant to let a new collaborator
pick the project up without further context.

> Scope: this guide covers **only** the `saturation_study/` folder. It reads the
> shared MMLU-Pro data from elsewhere in the repo but writes everything inside
> this folder.

---

## 1. Research question

AI-benchmark "saturation" is usually stated at the **aggregate-score** level
(e.g. Akhtar et al. 2026: top scores compressed relative to evaluation noise).
We ask the same question at the **question level**: when several models have
similar accuracy, do they get the *same* questions right/wrong (truly
saturated), differ *randomly* (uninformative noise), or differ in a
*structured* way (still informative — nested improvement)?

The formal write-up is in `report.tex` (and a duplicate in `report/report.tex`,
which is the canonical version with all figures). Read that first; this file is
the engineering companion.

---

## 2. Method (as currently implemented)

For each **target model** `m`, ranked by mean accuracy `p_m`:

**Reference bucket** (local set of comparably-scoring, weaker models):
```
eps_m = 1.96 * sqrt( p_m (1 - p_m) / n )            # Wald half-width, n = #questions
R_m   = { m' != m : p_m - eps_m <= p_m' <= p_m }    # lower-scoring, within one band
```
Note: this is a single band based on the **target's own** accuracy (NOT a
per-pair paired SE — that was the original report formulation and was replaced).
The upper bound `p_m + eps_m` is redundant since `p_m' <= p_m`. If `R_m` is empty
the model is **not tested** (5 of 2212 models — the very top — have empty buckets).

**Reference profile** (smoothed local item-difficulty), smoothing `alpha = 1/2`:
```
p_i^(R_m) = ( sum_{r in R_m} s_i^(r) + alpha ) / ( |R_m| + 2 alpha )
q_i       = 1 - p_i^(R_m)            # "local hardness" weight
```

**Null hypothesis (IMPORTANT — current version):** each question solved by an
**independent Bernoulli**, NOT conditioned on the model's total score `S_m`:
```
s_i^(m) ~ Bernoulli( p_i^(R_m) )    independently across i
```
This is a deliberate simplification of the report's original conditional null
(which fixed the solved count `S_m` and used a Fisher-noncentral-hypergeometric
/ conditional-Bernoulli distribution with odds `w_i = p_i/(1-p_i)`). Because we
dropped the `S_m` conditioning, the test now reflects **both** how many and
which questions the model solves — see the caveat in §6.

**Two test statistics** (one-sided, upper tail, complementary since
`T_solve + T_fail = sum_i q_i`):
```
Solve novelty:        T_solve = sum_i  s_i^(m)      q_i      # solves locally-hard Qs
Persistent failure:   T_fail  = sum_i (1 - s_i^(m)) q_i      # fails locally-hard Qs
```

**Monte Carlo p-value** with `B = 10,000` draws:
```
Z_i^(b) ~ Bernoulli(p_i),  T_b = sum_i Z_i^(b) q_i  (or (1-Z) q_i for fail)
pval    = (1 + #{ T_b >= T_obs }) / (B + 1)
pval_sd = sqrt( pval (1-pval) / B )                 # MC standard deviation (~1/sqrt(B))
```
Smallest reportable p-value is `1/(B+1) ≈ 1e-4`. A **closed-form normal
cross-check** is also reported (`pval_normal`), exact in the large-n limit:
```
mu_solve = sum_i p_i q_i,   var = sum_i p_i (1-p_i) q_i^2,   z = (T_obs - mu)/sqrt(var)
mu_fail  = sum_i q_i^2  (= sum_i (1-p_i) q_i),   z_fail = -z_solve   (exact complementarity)
```
`pval_normal` resolves p-values far below the MC floor (down to ~1e-100+).

---

## 3. Data

- **Source:** `data/processed/mmlu-pro/M1.csv` (relative to the repo root; lives
  OUTSIDE this folder and is shared with the rest of the repo).
- **Shape:** 2212 models × 12032 questions.
- **Columns:** `model`, `created_date`, `sha`, then one column per question
  (`0`, `1`, ... ), each a binary correctness indicator `s_i^(m) in {0,1}`.
- **Accuracy range:** 0.103 → 0.730. Top model: `MaziyarPanahi__calme-3.2-instruct-78b`
  (0.730). The top ~4 are a `calme`/`CalmeRys` 78B lineage, separated by a large
  accuracy gap from the rest (hence their empty buckets).

> ⚠️ **Working-directory note:** the test/plot scripts use `DATA_PATH =
> "data/processed/mmlu-pro/M1.csv"` and `FIG_DIR = "report/figures"`. These
> relative paths don't both resolve from the same cwd out of the box (data wants
> repo root, figures want this folder). When running, either adjust the two path
> constants at the top of each script or symlink, so the CSV is found and figures
> land in `saturation_study/report/figures/`. (Earlier versions used
> `../data/...` and were run from inside `saturation_study/`.)

---

## 4. Scripts (what to run)

Active pipeline (built during this project):

| Script | Purpose | Key outputs |
|---|---|---|
| `plot_heatmaps.py` | (model × question) heatmaps: binary correctness vs. smoothed reference profile; reference-bucket sizes | `report/figures/heatmaps_*`, `bucket_sizes_*` |
| `plot_accuracy.py` | Mean accuracy sorted-curve + accuracy-over-time (with best-so-far line); top-100/20 zooms | `accuracy_sorted_mmlu-pro*`, `accuracy_over_time_mmlu-pro.png` |
| `test_solve.py` | **Solve-novelty** test for all eligible models; MC + normal p-values | `solve_test_all.csv`, `solve_test_pval_all.png` |
| `test_fail.py` | **Persistent-failure** test for all eligible models | `fail_test_all.csv`, `fail_test_pval_all.png` |
| `plot_pval.py` | Re-plots solve p-values WITH ±1 MC-SD error bars (reads CSV, no re-run) | `solve_test_pval_all.png`, `solve_test_pval_top100.png` |
| `plot_accuracy_sig.py` | Sorted-accuracy plots colored by test p-value (continuous RdBu log scale); bar for all models, scatter for zooms; does both solve & fail | `accuracy_sorted_sig_*` (solve), `accuracy_sorted_fail_*` (fail) |

Runtime: `test_solve.py` / `test_fail.py` take ~10 min each (2207 models ×
B=10,000 MC draws, chunked at 1000 draws/batch). The plotting scripts are fast.
Both tests are reproducible (`SEED = 0`).

Pre-existing scripts from an earlier phase (NOT part of the current method;
they predate the report's formalism — treat as legacy / reference only):
`saturation_analysis.py`, `saturation_benchmark.py`, `saturation_definition.py`,
`saturation_sota.py`, `saturation_persistence.py`, `saturation_deep_dive.py`,
`saturation_stats.py`, `plot_performance_over_time.py`.

---

## 5. Outputs

**CSVs** (one row per tested model):
- `solve_test_all.csv`, `fail_test_all.csv` — columns:
  `model, rank, acc, bucket_size, S_m, T_obs, mu_null, z, pval_{solve|fail}, pval_sd, pval_normal`.
  `rank` = position by increasing accuracy (0 = lowest).
- `solve_test_top100.csv` — older top-100-only run (superseded by `_all`; kept
  for reference, lacks `rank`).

**Figures** (`report/figures/`, ~28 PNGs). Naming:
- `heatmaps_mmlu-pro[_nonzero][_alpha0][_top100|_top20].png` — left = binary
  `s_i^(m)`, right = reference profile `p_i^(R_m)`. `_nonzero` drops empty-bucket
  models; `_alpha0` uses no smoothing (empty buckets → blank/NaN).
- `bucket_sizes_mmlu-pro[_top100|_top20]_{rank|acc}.png` — `|R_m|` vs. rank or vs.
  accuracy.
- `accuracy_sorted_mmlu-pro[_top100|_top20].png` — plain sorted accuracy curve.
- `accuracy_over_time_mmlu-pro.png` — accuracy vs. release date + best-so-far.
- `solve_test_pval_all.png`, `solve_test_pval_top100.png`,
  `fail_test_pval_all.png` — p-value vs. rank (log y; solve ones have ±SD bars).
- `accuracy_sorted_sig_{all|top100|top20}.png` (solve) and
  `accuracy_sorted_fail_{all|top100|top20}.png` (fail) — sorted accuracy colored
  by p-value on a continuous RdBu log scale (red = small p, blue = large p, gray
  = untested). `_all` is a bar chart; zooms are scatter.

**Report:** `report/report.tex` (canonical, with `\includegraphics`) and the root
`report.tex` (methods text only, no figures — kept in sync for the method
sections). Compiles with `pdflatex` once `enumitem.sty` is installed (it was
missing in the dev sandbox but the markup is correct).

---

## 6. Key results so far

With `alpha = 1/2`, `B = 10,000`, on the **2207 / 2212** models with `|R_m| > 0`:

| Test | Significant at p<0.05 | Interpretation |
|---|---|---|
| Solve novelty | **690 / 2207 (31%)** | solves locally-hard Qs more than null → structured improvement |
| Persistent failure | **1089 / 2207 (49%)** | fails locally-hard Qs more than null → persistent hard subset |
| Both significant | **0** | impossible by construction (opposite tails of one statistic) |
| Neither | 428 (19%) | looks typical under the local null |

- **Complementarity verified:** `z_fail = -z_solve` to ~1e-3 (numerical).
- **Significance is NOT an accuracy effect:** red (significant) and blue points
  are interleaved across the whole accuracy range in
  `accuracy_sorted_sig_all.png` / `accuracy_sorted_fail_all.png`.
- **MC SD is a function of B only:** `SD = sqrt(p(1-p)/B)`; with B=10,000 it is
  ~1e-4 at the floor (≈100% relative → those points are coarse; use `pval_normal`)
  and ≤5e-3 at p=0.5. Increase B to tighten; SD shrinks like 1/sqrt(B).

⚠️ **Interpretation caveat (the big one):** because the current null is
unconditional (no `S_m` conditioning), `T_solve` scales with *how many* questions
a model solves, not only *which*. A model that simply solves more than its bucket
expects will tend to be solve-significant. With very small buckets the result can
be dominated by the bucket's accuracy gap rather than by genuine structure (e.g.
`CalmeRys`, bucket size 1). If you want to isolate *structure* from *count*,
restore the `S_m`-conditioned null (conditional Bernoulli sampling) — see §7.

---

## 7. Suggested next steps

1. **Conditional null option.** Re-add the `S_m`-conditioned test (sample
   fixed-size-`S_m` correct sets with odds `w_i = p_i/(1-p_i)`). Efficient exact
   sampler: tilt per-item probabilities so `sum tilde_p_i = S_m`, draw
   independent Bernoulli batches, keep rows whose total = `S_m` (rejection;
   tilting only improves acceptance, doesn't change the conditional law). Compare
   to the current unconditional results to separate "count" from "structure".
2. **Add fail-test error bars / report integration.** `plot_pval.py` only does
   the solve test; mirror it for fail. Add the fail-test paragraph + figures to
   `report/report.tex` Model-Level Results (solve is already in).
3. **Question-level aggregation (Section 3.2 of report, not yet built).** Rank
   questions by contribution `s_i^(m) q_i` (solve) and `(1-s_i^(m)) q_i` (fail),
   aggregate across target models → which items are solved-over-time, persistently
   hard, or no-longer-informative. This is the payoff the report promises but the
   code doesn't yet produce.
4. **Sensitivity analyses.** Vary `alpha` (0, 1/2, 1), the band level
   `alpha_agg` (z = 1.64 / 1.96 / 2.58), and check stability of the
   classifications and the top-contribution questions.
5. **Multiple testing.** 2207 simultaneous tests — apply BH-FDR if making
   per-model claims at scale.
6. **Generalize beyond MMLU-Pro.** The repo also has the
   `bbh+gpqa+ifeval+math+musr` suite; the pipeline is dataset-agnostic given the
   same CSV format.

---

## 8. Quick reproduce

```bash
# from a cwd where DATA_PATH and FIG_DIR resolve (see §3 note)
python3 plot_heatmaps.py        # heatmaps + bucket-size figures
python3 plot_accuracy.py        # accuracy curves
python3 test_solve.py           # ~10 min  -> solve_test_all.csv + p-value plot
python3 test_fail.py            # ~10 min  -> fail_test_all.csv  + p-value plot
python3 plot_pval.py            # solve p-value plots with ±SD error bars
python3 plot_accuracy_sig.py    # accuracy curves colored by p-value (solve + fail)
```

Constants worth knowing (top of the scripts): `ALPHA = 0.5`, `Z = 1.96`,
`B = 10_000`, `SEED = 0`, `CHUNK = 1_000`.
