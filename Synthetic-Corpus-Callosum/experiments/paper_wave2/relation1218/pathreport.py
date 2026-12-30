import json,glob,numpy as np
rows={}
for path in glob.glob('raw?.jsonl'):
 for line in open(path):
  i,d,q,a,t,_,n,c,_=json.loads(line)
  r=rows.setdefault((i,d,q),{})
  assert a not in r
  r[a]=t
  r['colors']=c
assert len(rows)==3072 and all(len(r)==21 for r in rows.values())
rng=np.random.default_rng(1218)
for d in (16,8,24):
 for q in (0,1):
  for group in (-1,0,1):
   rs=[rows[i,d,q] for i in range(512) if group<0 or i%2==group]
   print(d,q,group,len(rs),'replay mismatches',[sum(r['full_'+k]!=r[k] for r in rs) for k in ['base','wrong','third']])
   for m in ['full','pre','post','last','pair','rest','names','tail']:
    def hit(src,j):
     return np.array([int(r[m+'_'+src]==r['colors'][j]) for r in rs])
    j=3 if q else 1
    x=hit('wrong',j)-hit('third',j)
    print(m,hit('wrong',j).sum(),hit('third',j).sum(),hit('third',3 if q else 2).sum(),x.mean(),np.quantile(rng.choice(x,(5000,len(x))).mean(1),[.025,.975]))
