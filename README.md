# Saturation Study

Analysis of benchmark **saturation** for LLM evaluation, using the aggregated
finite-bank datasets (MMLU-Pro and BBH+GPQA+IFEval+MATH+MuSR) scraped from
HuggingFace's [Open LLM Leaderboard](https://huggingface.co/open-llm-leaderboard).

The data originates from the
[`efficiently-evaluating-llms`](https://github.com/skbwu/efficiently-evaluating-llms)
project; this repo is a standalone offshoot focused on the saturation analysis.

## Setup

```bash
git clone <this-repo-url>
cd saturation_study
bash setup_data.sh        # unzips the data banks (see "Data" below)
```

Requirements: Python 3 with `numpy`, `pandas`, `scipy`, `matplotlib`.

## Data

The large unzipped CSV banks (~1 GB total) are **not** tracked in git. Instead,
the two compressed archives ship with the repo and are unzipped on setup —
the same way the upstream repo distributes them:

| Archive (tracked, ~52 MB total)            | Unzips to                                      |
| ------------------------------------------ | ---------------------------------------------- |
| `data/processed/mmlu-pro.zip`              | `data/processed/mmlu-pro/`                     |
| `data/processed/bbh+gpqa+ifeval+math+musr.zip` | `data/processed/bbh+gpqa+ifeval+math+musr/` |

Each bank contains `M1.csv` / `M2.csv` (the historical $H$ and simulated new
models) plus variants under simulated missingness (`nfobs`, `p` descriptors).

Run `bash setup_data.sh` after cloning to reconstruct the folders the scripts
expect. The scripts read from `data/processed/...` relative to the repo root.

## Scripts

- `saturation_*.py` — core saturation analyses (definition, benchmark, SOTA,
  persistence, deep-dive, stats).
- `plot_*.py` — figures (accuracy, heatmaps, p-values, performance over time).
- `test_solve.py` / `test_fail.py` — Monte-Carlo significance tests.
- `report.tex`, `report/` — write-up and generated figures.

## Provenance

Raw scores were scraped with `data/aggregator_yes_mmlu_pro.py` and
`data/aggregator_non_mmlu_pro.py` (require your own HuggingFace API token).
The processed banks above are the result of that aggregation.
