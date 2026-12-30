source lock.sh
python auditq64/setup.py
p=()
for i in {0..7};do
CUDA_VISIBLE_DEVICES=$i python auditq64/replay.py --donor ../q84/Qwen3-8B-Base --reader ../q84/Qwen3-4B-Base --bridge auditq64/q.safetensors --device cuda --requests auditq64/$i.jsonl --out auditq64/$i.out >auditq64/$i.log 2>&1 & p+=($!)
done
for j in "${p[@]}";do wait "$j";done
touch auditq64/done
