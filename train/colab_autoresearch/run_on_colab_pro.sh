#!/usr/bin/env bash
# ==============================================================================
# KallpaCOER AutoResearch · 1-Command Launcher for Google Colab Pro (A100/L4/T4)
#
# Run this from your LOCAL terminal (outside sandboxed proxies):
#   bash train/colab_autoresearch/run_on_colab_pro.sh          # tries L4 -> T4
#   bash train/colab_autoresearch/run_on_colab_pro.sh A100     # tries A100 -> L4 -> T4
#   bash train/colab_autoresearch/run_on_colab_pro.sh T4       # cheapest (1.32 CU/hr)
# ==============================================================================
set -euo pipefail

COLAB="${COLAB_BIN:-$HOME/.local/bin/colab}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AR_DIR="$ROOT/train/colab_autoresearch"
OUT_LOCAL="$AR_DIR/outputs"
mkdir -p "$OUT_LOCAL"

SESSION="kallpacoer-pro-$$"
PREF_GPU="${1:-L4}"

cleanup() {
  echo ""
  echo "[ColabPro] Stopping session '$SESSION' to protect compute units..."
  "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
  "$COLAB" usage || true
}
trap cleanup EXIT

echo "[ColabPro] Checking account balance..."
"$COLAB" usage

# Auto-provision GPU with graceful fallback if a tier returns 503
declare -a GPU_ORDER
case "$PREF_GPU" in
  A100) GPU_ORDER=("A100" "L4" "T4") ;;
  L4)   GPU_ORDER=("L4" "T4") ;;
  T4)   GPU_ORDER=("T4") ;;
  *)    GPU_ORDER=("$PREF_GPU" "L4" "T4") ;;
esac

ALLOCATED=""
for g in "${GPU_ORDER[@]}"; do
  echo "[ColabPro] Requesting GPU=$g (session '$SESSION')..."
  if timeout 75 "$COLAB" new -s "$SESSION" --gpu "$g"; then
    ALLOCATED="$g"
    break
  fi
  echo "[ColabPro] GPU=$g unavailable/timed out; trying next tier..."
  "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
done

if [[ -z "$ALLOCATED" ]]; then
  echo "[ColabPro] ERROR: Could not allocate any GPU tier (${GPU_ORDER[*]})."
  exit 1
fi

echo "[ColabPro] Allocated GPU=$ALLOCATED on session '$SESSION'!"
"$COLAB" status -s "$SESSION"

echo "[ColabPro] Preparing remote directories & checking xgboost..."
echo '
import os, subprocess, torch
os.makedirs("/content/data", exist_ok=True)
os.makedirs("/content/work", exist_ok=True)
os.makedirs("/content/outputs", exist_ok=True)
print("Remote GPU:", torch.cuda.get_device_name(0), "| VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory/1e9, 1))
try:
    import xgboost
    print("XGBoost:", xgboost.__version__)
except Exception:
    subprocess.check_call(["pip", "install", "-q", "xgboost"])
    import xgboost
    print("Installed XGBoost:", xgboost.__version__)
' | "$COLAB" exec -s "$SESSION"

echo "[ColabPro] Uploading official Kaggle competition files (train/test/static/sample_submission)..."
DATA_SRC="$ROOT/hackathon-ia-pucp-2026"
[[ -f "$DATA_SRC/train.npz" ]] || DATA_SRC="$ROOT/data"
"$COLAB" upload -s "$SESSION" "$DATA_SRC/static.npz" /content/data/static.npz
"$COLAB" upload -s "$SESSION" "$DATA_SRC/test.npz" /content/data/test.npz
"$COLAB" upload -s "$SESSION" "$DATA_SRC/train.npz" /content/data/train.npz
"$COLAB" upload -s "$SESSION" "$DATA_SRC/sample_submission.csv" /content/data/sample_submission.csv

echo "[ColabPro] Uploading AutoResearch engine..."
"$COLAB" upload -s "$SESSION" "$AR_DIR/autoresearch_colab.py" /content/work/autoresearch_colab.py
"$COLAB" upload -s "$SESSION" "$AR_DIR/program.md" /content/work/program.md

echo "[ColabPro] Launching full Karpathy AutoResearch + 7-Family Multi-Paradigm Pipeline on $ALLOCATED..."
echo '
import subprocess, sys
cmd = [
    sys.executable, "-u", "/content/work/autoresearch_colab.py",
    "--data-dir", "/content/data",
    "--out-dir", "/content/outputs",
    "--stage", "all",
]
rc = subprocess.call(cmd)
if rc != 0:
    raise SystemExit(rc)
' | "$COLAB" exec -s "$SESSION"

echo "[ColabPro] Downloading verified artifacts back to $OUT_LOCAL..."
for fname in results.tsv winning_recipe.json cv_report.json modelo_colab_pro.pt submission_colab_pro.csv; do
  "$COLAB" download -s "$SESSION" "/content/outputs/$fname" "$OUT_LOCAL/$fname" || echo "  (warning: $fname not found)"
done

echo ""
echo "=================================================================="
echo "[ColabPro] DONE! Artifacts downloaded to: $OUT_LOCAL"
ls -lh "$OUT_LOCAL"
echo "=================================================================="
