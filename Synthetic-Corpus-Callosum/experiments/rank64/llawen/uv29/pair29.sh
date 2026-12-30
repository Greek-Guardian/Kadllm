set -eu
source lock.sh
python uv29/pair29.py
mkdir -p fiber/uv64
phase=$1
trap 'echo $? >fiber/uv64/$phase.exit' EXIT
p=()
for i in {0..7};do CUDA_VISIBLE_DEVICES=$i python -u uv29/run.py L $i uv64 "$phase" >fiber/uv64/$phase-$i.log 2>&1 & p+=($!);done
rc=0;for j in "${p[@]}";do wait "$j" || rc=1;done;exit "$rc"
