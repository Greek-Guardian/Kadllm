import json,sys,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'old')
from scoring import squad_score
data=json.load(open('old/inputs.json'))['squad']
ids=np.arange(32,512)
groups,idx=np.unique([data[i][4] for i in ids],return_inverse=True)
rng=np.random.default_rng(1218)
w=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=10000).astype(float)
den=w@np.bincount(idx)
def read(p):
 rows=sorted([r for j in (0,1) for r in map(json.loads,open(p/f'lane{j}.jsonl'))],key=lambda r:r['index'])
 assert [r['index'] for r in rows]==list(ids)
 assert all(data[i][2]==r['gold'] for i,r in zip(ids,rows))
 hits=np.array([squad_score(r['gold'],r['text'].strip() or None)[0] for r in rows],float)
 assert hits.sum()==json.load(open(p/'report.json'))['correct']
 return hits
def summarise(a,b):
 d=a-b
 lo,hi=np.quantile(100*(w@np.bincount(idx,weights=d))/den,[.025,.975])
 return dict(n=480,passages=len(groups),diff_pp=d.mean()*100,lo=lo,hi=hi)
out={}
assert read(Path('old')).sum()==95
for t in (8,32,128,512):
 for c in 'fol':
  pairs=[]
  for s in (12181,12182):
   paths=[Path(f'repih{s}-{a}1024-{t}-LS') for a in ('i',c)]
   if not all((p/'verified').exists() for p in paths):continue
   a,b=map(read,paths)
   pairs.append((a,b))
   out[f'{s}-{t}-i_vs_{c}']=dict(**summarise(a,b),i=int(a.sum()),control=int(b.sum()),wins=int(sum(a>b)),losses=int(sum(a<b)))
  if len(pairs)==2:out[f'mean-{t}-i_vs_{c}']=summarise(*np.mean(pairs,axis=0))
Path('paired.tmp').write_text(json.dumps(out,indent=2))
Path('paired.tmp').replace('paired.json')
print('groups',len(groups),'contrasts',len(out))
