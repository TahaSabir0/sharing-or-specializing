#!/bin/bash
# ReXGradient external test RERUN on 8-bit images (5 Dec 2026), end to end, one durable process:
#   1. the 3 eval chains (code/eval/jobs/ext/rexfix_chain{1,2,3}.txt, 34 jobs, eval_harness.py) at once;
#   2. once all 3 have exited: 2 score workers (CRIMSON + GREEN; GREEN serialized by a lock: one GREEN
#      process needs 68-74 GB, so it cannot share the card with evals or with another GREEN);
#   3. ext_bootstrap.py on all 4 rows (OmniMedVQA rows unchanged), Holm over 4, --drop-unscored.
#   nohup bash code/eval/run_rexfix.sh > /data/ugrip2026/journal/runs/ext/rexfix.log 2>&1 &
# Before: the invalid first-run folders must be moved out of runs/ext (they would be skipped as done).
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
EXT=/data/ugrip2026/journal/runs/ext
cd "$REPO"
log() { echo "[$(date -Is)] $*"; }
for k in 1 2 3; do
  while read -r NAME ARGS; do
    OUT=$(sed -n 's/.*--out_dir \([^ ]*\).*/\1/p' <<< "$ARGS")
    [ -e "$OUT" ] && { log "refusing: $OUT exists (move the invalid run aside first)"; exit 2; }
  done < <(grep -v '^\s*#' code/eval/jobs/ext/rexfix_chain$k.txt | grep -v '^\s*$')
done
log "start evals (repo $(git rev-parse --short HEAD))"
for k in 1 2 3; do
  EVAL_PY=code/eval/eval_harness.py JOURNAL_RUNS=$EXT \
    bash code/eval/run_eval_chain.sh code/eval/jobs/ext/rexfix_chain$k.txt > $EXT/evalchain_rexfix$k.log 2>&1 &
  sleep 60
done
wait
log "evals done: $(grep -h 'end eval' $EXT/evalchain_rexfix*.log | grep -c 'rc=0') rc=0 of 34"
for w in 1 2; do
  EVAL_LOGS="$EXT/evalchain_rexfix*.log" GREEN_LOCK=$EXT/.green.lock \
    bash code/eval/run_ext_score_chain.sh code/eval/jobs/ext/rexfix_chain{1,2,3}.txt > $EXT/scorechain_rexfix$w.log 2>&1 &
  sleep 30
done
wait
log "scoring done: $(grep -h 'done ext_rex' $EXT/scorechain_rexfix*.log | grep -c 'rc=0') rc=0 of 34"
source /data/ugrip2026/miniconda3/etc/profile.d/conda.sh; conda activate flare-blackwell-v5
mkdir -p $EXT/rexfix_results
python code/analysis/ext_bootstrap.py --runs $EXT --out $EXT/rexfix_results --B 10000 --drop-unscored
log "bootstrap rc=$? -> $EXT/rexfix_results"
log "rexfix done"
