#!/usr/bin/env bash
# 等待去重后的完整数据清单。只监控本次构建与训练的进程组。
set -euo pipefail
pool=$1
builder=$2
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p single-pass-v1/logs
used_bytes(){ df -B1 --output=used . | tail -1; }
children=()
stop_own_jobs(){
  for pid in "${children[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
}
trap stop_own_jobs TERM INT
check_budget(){
  if [[ $pool == Llama-3.2-3B ]] && (( $(used_bytes) >= 2800000000000 )); then
    kill -TERM -- "-$(cat "$HOME/.cache/webshell/jobs/$builder/pgid")" 2>/dev/null || true
    stop_own_jobs
    echo "Reached filesystem budget"; exit 1
  fi
}
stream=single-pass-v1/$pool/stream
mkdir -p "$stream"
setsid bash -c 'python -u relay_stream_publish.py "$1" "$2" || { touch "$3/FAILED"; exit 1; }' _ "$pool" "$builder" "$stream" >"$stream/publisher.log" 2>&1 &
children+=("$!")
until [[ -s $stream/counts.json ]]; do
  check_budget
  test ! -e "$stream/FAILED"
  sleep 1
done
launch(){
  local key=$1 devices=$2 n=$3
  CUDA_VISIBLE_DEVICES="$devices" setsid python -m torch.distributed.run --standalone --nproc-per-node="$n" relay_single_pass_train.py "$key" >"single-pass-v1/logs/$key.log" 2>&1 &
  children+=("$!")
}
if [[ $pool == Llama-3.2-3B ]]; then
  launch smol-llama 0,1,2,3 4
  launch llama-smol 4,5,6,7 4
else
  if python -c 'import sys,yaml; sys.exit(not yaml.safe_load(open("common_endpoints.yaml"))["pairs"]["llama-qwen"].get("precompute_alignment"))'; then
    start=$(python -c 'from pathlib import Path; import torch; p=Path("single-pass-v1/runs/llama-qwen/latest.pt"); print(torch.load(p,map_location="cpu",weights_only=True)["step"] if p.exists() else 0)')
    setsid python -u relay_plan_stream.py llama-qwen "single-pass-v1/$pool/alignment-plans/llama-qwen" --start "$start" >"$stream/alignment-plans.log" 2>&1 &
    children+=("$!")
  fi
  launch llama-qwen 0,1,2,3,4,5,6,7 8
fi
while :; do
  check_budget
  active=0
  for pid in "${children[@]}"; do if kill -0 "$pid" 2>/dev/null; then active=1; fi; done
  ((active)) || break
  sleep 5
done
rc=0
for pid in "${children[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
