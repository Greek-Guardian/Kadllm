import sys,os,hashlib,json,math
from pathlib import Path
from relay import engine
from vllm import SamplingParams
key=sys.argv[1]
llm,t=engine(key)
d=Path('update1218')
sha=hashlib.sha256((Path('models/Qwen3.5-4B-Base/config.json') if key=='qwen' else Path(key+'.pt')).read_bytes()).hexdigest()
enc=lambda x:t.encode(x,add_special_tokens=False)
p=d/('lp'+key+'.jsonl')
seen=[json.loads(row) for row in p.open()] if p.exists() else []
assert all(x['sha']==sha and x['index']==i for i,x in enumerate(seen))
with p.open('a',buffering=1) as f:
 for x in map(json.loads,(d/'input.jsonl').open()):
  if x['index']<len(seen):continue
  prefix=x['prompt'];ids=enc(prefix);scores=[]
  for k in ('new','old'):
   z=enc(prefix+' '+x[k])
   assert z[:len(ids)]==ids and len(z)>len(ids)
   o=llm.generate([dict(prompt_token_ids=z)],SamplingParams(temperature=0,max_tokens=1,prompt_logprobs=1,detokenize=False),use_tqdm=False)[0]
   scores.append(sum(o.prompt_logprobs[j][z[j]].logprob for j in range(len(ids),len(z))))
  assert all(math.isfinite(s) for s in scores)
  print(json.dumps(dict(**x,sha=sha,new_lp=scores[0],old_lp=scores[1],margin=scores[0]-scores[1])),file=f)
