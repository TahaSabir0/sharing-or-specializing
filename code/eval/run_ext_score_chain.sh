#!/bin/bash
# Score external-test eval folders one after another (OmniMedVQA on CPU; ReXGradient CRIMSON + GREEN on GPU 1).
#   nohup bash code/eval/run_ext_score_chain.sh JOBFILE > /data/ugrip2026/journal/runs/ext/scorechain_X.log 2>&1 &
# JOBFILE: the eval job file (code/eval/jobs/ext/*.txt): each line's --out_dir is scored once its eval has
# finished (waits for <out_dir>/metrics.json, which score_run.py writes after a successful eval).
#   ext_omni_*: omni_score.py -> omni_metrics.json + omni_metrics_items.jsonl
#   ext_rex_*:  crimson_box.sh (batch 1, as on the holdout) -> crimson_metrics.json + crimson_per_sample.jsonl
#               score_green.py (env people/taha/envs/green)   -> green_metrics.json + green_metrics_per_sample.jsonl
# Skips a step whose output already exists (resumable).
set -uo pipefail
GPU="${GPU:-1}"
if [ "$GPU" != "1" ] && [ -z "${ALLOW_OTHER_GPU:-}" ]; then
  echo "refusing GPU $GPU: our Blackwell allocation is GPU 1" >&2; exit 2
fi
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DECKS="${EXT_DECKS:-/data/ugrip2026/journal/data/ext}"
GREEN_PY="${GREEN_PY:-/data/ugrip2026/journal/people/taha/envs/green/bin/python}"
source "${CONDA_SH:-/data/ugrip2026/miniconda3/etc/profile.d/conda.sh}"
cd "$REPO"
grep -v '^\s*#' "$1" | grep -v '^\s*$' | grep -v '^WAIT_FOR' | while read -r NAME ARGS; do
  OUT=$(sed -n 's/.*--out_dir \([^ ]*\).*/\1/p' <<< "$ARGS")
  DECK=$(sed -n 's/.*--data \([^ ]*\).*/\1/p' <<< "$ARGS")
  until [ -f "$OUT/metrics.json" ]; do sleep 120; done
  echo "[$(date -Is)] score $NAME"
  case "$NAME" in
    ext_omni_*)
      [ -f "$OUT/omni_metrics.json" ] || { conda activate "${CONDA_ENV:-flare-blackwell-v5}";
        python code/external/omni_score.py --pred "$OUT/cls.jsonl" --deck "$DECK" --out "$OUT/omni_metrics.json"; } ;;
    ext_rex_*)
      [ -f "$OUT/crimson_per_sample.jsonl" ] || GPU=$GPU bash code/eval/crimson_box.sh "$OUT"
      [ -f "$OUT/green_metrics_per_sample.jsonl" ] || CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 "$GREEN_PY" \
          code/eval/score_green.py --pred "$OUT/reportgen_pairs.jsonl" --out "$OUT/green_metrics.json" ;;
  esac
  echo "[$(date -Is)] done $NAME rc=$?"
done
echo "[$(date -Is)] score chain done"
