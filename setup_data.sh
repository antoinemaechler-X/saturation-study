#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Reconstruct the data/ folder after cloning.
#
# The large CSV banks (~1 GB unzipped) are not tracked in git. Instead, the
# two compressed archives ship with the repo (data/processed/*.zip), exactly
# like the upstream repo (https://github.com/skbwu/efficiently-evaluating-llms).
# This script unzips them into the folders the analysis scripts expect.
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")"

echo "Unzipping MMLU-Pro bank -> data/processed/mmlu-pro/"
unzip -o data/processed/mmlu-pro.zip -d data/processed/mmlu-pro/ >/dev/null

echo "Unzipping BBH+GPQA+IFEval+MATH+MuSR bank -> data/processed/bbh+gpqa+ifeval+math+musr/"
unzip -o "data/processed/bbh+gpqa+ifeval+math+musr.zip" -d "data/processed/bbh+gpqa+ifeval+math+musr/" >/dev/null

echo "Done. data/processed/{mmlu-pro,bbh+gpqa+ifeval+math+musr}/ are ready."
