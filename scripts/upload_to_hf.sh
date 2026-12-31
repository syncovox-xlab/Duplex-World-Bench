#!/usr/bin/env bash
# Upload license-compliant Parquet dataset splits & Dataset Card to HuggingFace Datasets.
# Prerequisite: run `hf auth login` (or export HF_TOKEN=hf_...) first.
#
# Usage:
#   bash scripts/upload_to_hf.sh syncovox-xlab/Duplex-World-Bench ./hf_release

set -euo pipefail

REPO_ID="${1:-syncovox-xlab/Duplex-World-Bench}"
RELEASE_DIR="${2:-./hf_release}"

if [ ! -d "${RELEASE_DIR}" ]; then
  echo "Error: ${RELEASE_DIR} not found. Run duplex_world_bench.package_hf first." >&2
  exit 1
fi

hf repo create "${REPO_ID}" --repo-type dataset --exist-ok
hf upload-large-folder "${REPO_ID}" "${RELEASE_DIR}" --repo-type dataset
echo "[Done] Uploaded ${RELEASE_DIR} -> https://huggingface.co/datasets/${REPO_ID}"
