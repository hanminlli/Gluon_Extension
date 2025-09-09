#!/usr/bin/env bash
set -euo pipefail

# ── Conda setup ────────────────────────────────────────────
CONDA_BASE=$(conda info --base)
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate gluon

# ── directories ────────────────────────────────────────────
CFG_DIR="./exp_test_configs"      # JSON configs live here
ROOT_LOG_DIR="./shell_log"     # parent folder for per-run log folders
mkdir -p "${ROOT_LOG_DIR}"

# ── loop over every config ─────────────────────────────────
for cfg in "${CFG_DIR}"/*.json; do
  name=$(basename "${cfg}" .json)
  ts=$(date +%Y%m%d_%H%M%S)

  RUN_LOG_DIR="${ROOT_LOG_DIR}/${name}_${ts}"
  mkdir -p "${RUN_LOG_DIR}"

  stdout_file="${RUN_LOG_DIR}/stdout.log"
  stderr_file="${RUN_LOG_DIR}/stderr.log"

  echo "=== Running config: ${name} @ ${ts} ===" | tee -a "${stdout_file}"

  # ---------- launch training ----------
  torchrun --standalone --nproc_per_node=1 \
    ./train_layerwise_exp12.py \
    --config-file "${cfg}" \
    >>"${stdout_file}" 2>>"${stderr_file}"

  rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "!!! ${name} FAILED with exit code ${rc}" | tee -a "${stdout_file}" "${stderr_file}"
  else
    echo "=== Finished ${name} (logs in ${RUN_LOG_DIR}) ===" | tee -a "${stdout_file}"
  fi
done
