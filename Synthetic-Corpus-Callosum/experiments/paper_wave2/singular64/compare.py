import json,pathlib,hashlib,numpy as np
P=pathlib.Path
src=list(map(json.loads,open('sv2102-0/input.jsonl')))
meta=json.load(open('axis2102/meta.json'))
meta.update(json.load(open('extra2110/meta.json')))
vals={};stats={}
def read(k,files):
 h=hashlib.sha256(P(k+'.pt').read_bytes()).hexdigest()
 if k in meta:assert meta[k]['sha']==h
 data=[x for f in files for x in map(json.loads,open(f)) if x['task']=='analogy']
 assert len(data)==4480 and all(x['prompt']==y['prompt'] and x['gold']==y['gold'] and y['sha']==h and y['arm']==k for x,y in zip(src,data))
 a=np.array([x['output'].strip().casefold()==x['gold'].casefold() for x in data],int)
 vals[k]=a[896:].reshape(14,128,2)
 stats[k]=[int(a[:896].sum()),int(a[896:].sum()),int(vals[k].all(2).sum()),sum(not x['output'].strip() for x in data[896:]),sum(x['stop']=='length' for x in data[896:])]
for k in ('base','r1536','r2304','r2368'):
 read(k,[('real2043-high/' if k in ('r2304','r2368') else 'b6real0014/')+k+'.jsonl','analog2049/'+k+'.jsonl'])
for f in sorted(P('.').glob('sv2102-*/ax*.done')):read(f.stem,[f.with_suffix('.jsonl')])
rng=np.random.default_rng(2102);idx=rng.integers(14,size=(20000,14))
def compare(a,b):
 diff=(a-b).mean((1,2))*100
 return [round(float(x),3) for x in (diff.mean(),*np.percentile(diff[idx].mean(1),[2.5,97.5]))]
out={'scores':stats,'r2368-r2304':compare(vals['r2368'],vals['r2304'])}
for op,ref in [('add','r1536'),('drop','base')]:
 v=vals['ax21'+op+'target'];z=vals[ref]
 out[op]=dict(delta=compare(v,z),gain=int((v>z).sum()),loss=int((v<z).sum()))
 for g in ['rand','near']:
  controls=[a for k,a in vals.items() if k.startswith('ax21'+op+g)]
  if controls:
   scores=[int(t.sum()) for t in controls]
   out[op][g]=dict(n=len(scores),scores=scores,target_minus_mean=compare(v,np.mean(controls,axis=0)))
for k in vals:
 if k.startswith('ax21alt'):
  out[k]=compare(vals['r2368'],vals[k])
print(len(vals)-4,{k:v for k,v in out.items() if k!='scores'})
print({k:v for k,v in stats.items() if 'target' in k or k in ('base','r1536','r2304','r2368')})
json.dump(out,open('axis2102/comparison.json','w'),indent=2)
