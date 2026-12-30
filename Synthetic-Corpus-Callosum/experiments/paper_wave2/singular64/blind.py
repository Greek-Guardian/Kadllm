import json,re,glob,hashlib,numpy as np
from pathlib import Path
src=list(map(json.loads,open('sv2102-0/input.jsonl')))
meta=json.load(open('axis2102/meta.json'));meta.update(json.load(open('extra2110/meta.json')))
def first(s):
 m=re.match(r'[\w-]+',s)
 return m[0] if m else ''
assert all(first(x['gold'])==x['gold'] for x in src)
def score(x):
 t=x['output'].strip().casefold();g=x['gold'].casefold()
 return [t==g,t.rstrip('.,;:!?。！？')==g,first(t)==g]
v={};out={}
def read(k,files):
 a=[x for f in files for x in map(json.loads,open(f)) if x['task']=='analogy']
 h=meta[k]['sha'] if k in meta else Path(k+'.sha').read_text().strip()
 assert len(a)==4480 and all(x['prompt']==y['prompt'] and x['gold']==y['gold'] and y['sha']==h and y['arm']==k for x,y in zip(src,a))
 t=np.array(list(map(score,a)),int)
 v[k]=t[896:].reshape(14,128,2,3)
 out[k]=[t[:896].sum(0).tolist(),t[896:].sum(0).tolist(),v[k].all(2).sum((0,1)).tolist()]
for k in ['base','r1536','r2304','r2368']:
 read(k,[('real2043-high/' if k in ('r2304','r2368') else 'b6real0014/')+k+'.jsonl','analog2049/'+k+'.jsonl'])
for f in sorted(Path('.').glob('sv2102-*/ax*.done')):read(f.stem,[f.with_suffix('.jsonl')])
idx=np.random.default_rng(2102).integers(14,size=(20000,14))
def diff(a,b):
 x=(a-b).mean((1,2))*100
 return np.round(np.vstack([x.mean(0),np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)]).T,3).tolist()
res={'scores':out}
for a,b in [('r2368','r2304'),('ax21addtarget','r1536'),('ax21droptarget','base')]:
 res[a]=diff(v[a],v[b])
for prefix,k in [('ax21addrand','ax21addtarget'),('ax21droprand','ax21droptarget'),('ax21addnear','ax21addtarget'),('ax21dropnear','ax21droptarget'),('ax21alt','r2368')]:
 arr=[t for name,t in v.items() if name.startswith(prefix) and name!='ax21alt0']
 if not arr:continue
 z=np.array(arr);s=z.sum((1,2,3))
 res[prefix]=[len(s),s.min(0).tolist(),s.mean(0).round(2).tolist(),s.max(0).tolist(),diff(v[k],z.mean(0))]
print(len(out),{k:t for k,t in out.items() if not re.search(r'\d$',k) or k.startswith('r') or k=='ax21alt0'})
print({k:t for k,t in res.items() if k!='scores'})
Path('axis2102/blind.json').write_text(json.dumps(res))
