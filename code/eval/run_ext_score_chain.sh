#!/bin/bash
# Score external-test eval folders as they finish (OmniMedVQA on CPU; ReXGradient CRIMSON + GREEN on GPU 1).
#   nohup bash code/eval/run_ext_score_chain.sh JOBFILE [JOBFILE...] > /data/ugrip2026/journal/runs/ext/scorechain_X.log 2>&1 &
# JOBFILEs: eval job files (code/eval/jobs/ext/*.txt). Each line's --out_dir is scored once its eval has
# finished (<out_dir>/metrics.json, written by score_run.py after a successful eval), in whatever order the
# evals finish. Several workers can share the same job files: a folder is claimed atomically
# (mkdir <out_dir>/.score_claim) so it is scored once. A worker stops when every folder is scored, or is
# claimed by another worker, or its eval failed (EVAL_LOGS: the eval-chain logs; a job whose
# "end eval <name> rc=" is not 0 is reported and skipped).
#   ext_omni_*: omni_score.py -> omni_metrics.json + omni_metrics_items.jsonl
#   ext_rex_*:  crimson_box.sh (batch 1, as on the holdout) -> crimson_metrics.json + crimson_per_sample.jsonl
#               score_green.py (env people/taha/envs/green)   -> green_metrics.json + green_metrics_per_sample.jsonl
# Resumable: a step whose output exists is skipped; remove a stale .score_claim to re-score a folder.
set -uo pipefail
GPU="${GPU:-1}"
if [ "$GPU" != "1" ] && [ -z "${ALLOW_OTHER_GPU:-}" ]; then
  echo "refusing GPU $GPU: our Blackwell allocation is GPU 1" >&2; exit 2
fi
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
GREEN_PY="${GREEN_PY:-/data/ugrip2026/journal/people/taha/envs/green/bin/python}"
EVAL_LOGS="${EVAL_LOGS:-/data/ugrip2026/journal/runs/ext/evalchain_*.log}"
source "${CONDA_SH:-/data/ugrip2026/miniconda3/etc/profile.d/conda.sh}"
cd "$REPO"
mapfile -t JOBS < <(cat "$@" | grep -v '^\s*#' | grep -v '^\s*$' | grep -v '^WAIT_FOR')

score_one() {  # NAME OUT DECK
  local NAME=$1 OUT=$2 DECK=$3 RC=0
  echo "[$(date -Is)] score $NAME"
  case "$NAME" in
    ext_omni_*)
      [ -f "$OUT/omni_metrics.json" ] || { conda activate "${CONDA_ENV:-flare-blackwell-v5}";
        python code/external/omni_score.py --pred "$OUT/cls.jsonl" --deck "$DECK" --out "$OUT/omni_metrics.json"; } || RC=$? ;;
    ext_rex_*)
      [ -f "$OUT/crimson_per_sample.jsonl" ] || GPU=$GPU bash code/eval/crimson_box.sh "$OUT" || RC=$?
      # One GREEN at a time on the card (one GREEN process uses 68-74 GB; two together hit CUDA OOM, 2-4 Dec):
      # workers share the lock file GREEN_LOCK; CRIMSON is not locked.
      [ -f "$OUT/green_metrics_per_sample.jsonl" ] || flock "${GREEN_LOCK:-/data/ugrip2026/journal/runs/ext/.green.lock}" \
          env CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 "$GREEN_PY" \
          code/eval/score_green.py --pred "$OUT/reportgen_pairs.jsonl" --out "$OUT/green_metrics.json" || RC=$? ;;
  esac
  [ $RC -eq 0 ] && touch "$OUT/.scored"
  echo "[$(date -Is)] done $NAME rc=$RC"
}

while :; do
  left=0
  for line in "${JOBS[@]}"; do
    read -r NAME ARGS <<< "$line"
    OUT=$(sed -n 's/.*--out_dir \([^ ]*\).*/\1/p' <<< "$ARGS")
    DECK=$(sed -n 's/.*--data \([^ ]*\).*/\1/p' <<< "$ARGS")
    [ -e "$OUT/.scored" ] || [ -d "$OUT/.score_claim" ] && continue
    if [ -f "$OUT/metrics.json" ]; then
      mkdir "$OUT/.score_claim" 2>/dev/null && score_one "$NAME" "$OUT" "$DECK"
      continue
    fi
    if grep -hq "end eval $NAME rc=[1-9]" $EVAL_LOGS 2>/dev/null; then
      mkdir -p "$OUT" && mkdir "$OUT/.score_claim" 2>/dev/null && echo "[$(date -Is)] SKIP $NAME: eval failed"
      continue
    fi
    left=$((left + 1))
  done
  [ $left -eq 0 ] && break
  sleep 120
done
echo "[$(date -Is)] score chain done"
