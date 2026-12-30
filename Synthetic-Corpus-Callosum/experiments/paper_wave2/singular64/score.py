import json,numpy as np,pathlib
P=pathlib.Path
def rows(p):return list(map(json.loads,open(p)))
src=rows('input.jsonl');m=json.load(open('meta.json'))
def check(data,k):
 assert len(data)==4480 and all(x['prompt']==y['prompt'] and x['gold']==y['gold'] and y['arm']==k and y['engine'].startswith('0.11.2') for x,y in zip(src,data))
 return np.array([x['output'].strip().casefold()==x['gold'].casefold() for x in data])
out={}
for k in ['base','r1536']+[l.split()[1][:-3] for l in open('sha')]:
 if k in m:
  data=rows(k+'.jsonl')
  assert all(x['sha']==m[k]['sha'] for x in data)
 else:data=[x for x in rows('../b6real0014/'+k+'.jsonl') if x['task']=='analogy']+rows('../analog2049/'+k+'.jsonl')
 a=check(data,k)
 out[k]=dict(original=int(a[:896].sum()),held=int(a[896:].sum()),both=int(a[896:].reshape(-1,2).all(1).sum()),empty=sum(not x['output'].strip() for x in data),length=sum(x['stop']=='length' for x in data))
P('summary.json').write_text(json.dumps(out))
