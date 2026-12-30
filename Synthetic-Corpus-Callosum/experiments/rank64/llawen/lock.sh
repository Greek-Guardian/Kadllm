set -euo pipefail
export PYTHONPATH=$PWD:$PWD/code HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
exec 7>../queue.lock 8>../bench.lock 9>../migrate1058/formal.lock
for f in 7 8 9;do flock -n "$f";done
for i in {0..7};do exec {fd}>../b2query2313/gpu-$i.lock;flock -n "$fd";done
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test -f verified
