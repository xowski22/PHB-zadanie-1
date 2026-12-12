#!/usr/bin/env bash
# Live view of a Slurm job's log (training or predictions).
#   bash slurm/follow.sh                          # your newest job (queued or running), any name
#   bash slurm/follow.sh 123590                   # a given job id
#   bash slurm/follow.sh --submit                 # sbatch slurm/finetune.sbatch, then follow it
#   bash slurm/follow.sh --submit slurm/predict.sbatch
#   bash slurm/follow.sh --loss        # only the loss lines and the final results, no progress bar
# Ctrl+C stops watching; the job keeps running.
set -euo pipefail
cd "$(dirname "$0")/.."

loss_only=0 jid="" submit=0 script=slurm/finetune.sbatch
for a in "$@"; do
  case $a in
    --submit)  submit=1 ;;
    --loss)    loss_only=1 ;;
    *.sbatch)  script=$a ;;
    *)         jid=$a ;;
  esac
done
if [ "$submit" = 1 ]; then jid=$(sbatch --parsable "$script"); echo "submitted job $jid ($script)"; fi
if [ -z "$jid" ]; then   # newest queued/running job, else the newest log file
  jid=$(squeue -u "$USER" -h -o "%i" | sort -n | tail -1)
  if [ -z "$jid" ]; then
    newest=$(ls -t logs/*-*.out 2>/dev/null | head -1 || true)
    jid=${newest##*-}; jid=${jid%.out}
  fi
fi
[ -n "$jid" ] || { echo "no job found"; exit 1; }
log=$(scontrol show job "$jid" 2>/dev/null | sed -n 's/^ *StdOut=//p' || true)      # resolved path while queued/running
[ -n "$log" ] || log=$(ls logs/*-"$jid".out 2>/dev/null | head -1 || true)
[ -n "$log" ] || log="logs/coderank-ft-$jid.out"

# wait while the job is pending
while state=$(squeue -j "$jid" -h -o "%T" 2>/dev/null) && [ "$state" = "PENDING" ]; do
  printf '\rjob %s: PENDING (%s)   ' "$jid" "$(squeue -j "$jid" -h -o "%r")"
  sleep 10
done
echo
echo "job $jid: ${state:-finished} -> $log"

# tail -F waits for the file and keeps following it; tqdm redraws its bar with \r
if [ "$loss_only" = 1 ]; then
  tail -n +1 -F "$log" | tr '\r' '\n' | grep --line-buffered -E "'loss'|train_runtime|MRR@100|saved|VALID|Error|error|Traceback|CANCELLED"
else
  tail -n +1 -F "$log"
fi
