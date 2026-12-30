import numpy as np,json,hashlib
from pathlib import Path
d=Path('update1218')
data=list(map(json.loads,open(d/'input.jsonl')))
assert len(data)==6144
def load(k):
 rows=list(map(json.loads,open(d/(k+'.jsonl'))))
 assert len(rows)==6144
 sha=hashlib.sha256(Path('models/Qwen3.5-4B-Base/config.json' if k=='qwen' else k+'.pt').read_bytes()).hexdigest()
 assert all(x['sha']==sha and all(x[i]==v for i,v in y.items()) and x['engine'].startswith('0.18.') for x,y in zip(rows,data))
 return np.array([[x['output'].strip()==x['gold'],x['output'].strip()==x['old'],not x['output'].strip()] for x in rows],dtype=float).reshape(2,256,2,2,3,3)
n,b=load('qwen'),load('grpo')
out=[]
rng=np.random.default_rng(1218)
for key in ['u18r1024','u18r1536']:
 r=load(key)
 for s in range(2):
  for k in range(2):
   a=np.stack([x[s,:,k] for x in (n,b,r)],1)
   for tag,m in [('all',np.ones(256,bool)),('read',a[:,:,:,0,0].all((1,2)))]:
    z=a[m].mean(2)
    v=dict(arm=key,seed=s+121801,kind=['digit','letter'][k],subset=tag,n=int(m.sum()))
    if len(z):
     h=z[:,:,1,0]-z[:,:,2,0]
     delta=h[:,2]-h[:,1]
     ci=np.percentile(rng.choice(delta,(20000,len(z))).mean(1),[2.5,97.5])
     v.update(native_full_rank=z.mean(0).tolist(),did=delta.mean(),ci=ci.tolist())
    out.append(v)
print(json.dumps(out))
