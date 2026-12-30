import json,glob,numpy as np
rows={}
for path in glob.glob('raw*.jsonl'):
 for line in open(path):
  i,d,q,a,t,_,n,c,_=json.loads(line)
  r=rows.setdefault((i,d,q),{})
  assert a not in r
  r[a]=c.index(t) if t in c else -1
assert len(rows)==512*6 and all(len(r)==8 for r in rows.values())
rng=np.random.default_rng(1218)
for d in [16,8,24]:
 for q in [0,1]:
  for group in [-1,0,1]:
   rs=[rows[i,d,q] for i in range(512) if group<0 or i%2==group]
   for strict in [False,True]:
    data=[r for r in rs if not strict or all(r[a]==(3 if q else j) for j,a in enumerate(['base','wrong','third']))]
    if not data:continue
    print(d,q,group,strict,len(data),'self discrepancy',sum(r['base']!=r['self'] for r in data))
    for a in ['self','transfer','foil','energy','random']:
     print(a,[sum(r[a]==j for r in data) for j in [-1,0,1,2,3]])
    for a in ['self','foil','energy','random']:
     x=np.array([int(r['transfer']==(3 if q else 1))-int(r[a]==(3 if q else 1)) for r in data])
     print('transfer minus',a,x.mean(),np.quantile(rng.choice(x,(5000,len(x))).mean(1),[.025,.975]))
