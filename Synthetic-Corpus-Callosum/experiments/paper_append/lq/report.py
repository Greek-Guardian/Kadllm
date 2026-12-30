import json,random,csv,numpy as np,hashlib
from pathlib import Path
from collections import defaultdict
arms='llama qwen kl grpo random ridge proc mse ce'.split()
root=Path('main');out=Path('evidence');out.mkdir(exist_ok=True)
counts=dict(arc=1172,hella=10042,wino=1267,lambada=5153,gsm8k=1319,math500=500,svamp=1000,squad=512,articles=120,free=16)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
 if not rows:return
 with (out/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def rep(t):
 return 1-len(set(zip(t,t[1:],t[2:],t[3:])))/(len(t)-3) if len(t)>3 else None
cases=[];metrics=[];man=[];hits={};blind=[]
for arm in arms:
 p=root/f'{arm}-relay-0.jsonl'
 if not p.exists():continue
 seen=set();a=defaultdict(dict);sha=None
 for line in p.open():
  if not line.endswith('\n'):break
  r=json.loads(line);k=r['task'];i=r['index']
  assert 0<=i<counts[k] and (k,i) not in seen and r['arm']==arm and r['backend']=='vllm-0.18.0'
  seen.add((k,i));sha=sha or r['sha'];assert sha==r['sha']
  if k=='squad' and i<32:continue
  a[k][i]=r
 if not sha:continue
 if arm not in ['llama','qwen']:assert sha==digest(arm+'.pt')
 done=(root/(arm+'.done')).exists()
 if done:assert len(seen)==21101
 man.append(dict(arm=arm,path=str(p),rows=len(seen),verified=done,sha=sha,result_sha=digest(p) if done else '',inputs=digest('inputs.json'),free_source=digest('source16.jsonl')))
 for k,n in counts.items():
  start=32 if k=='squad' else 0;sel=random.Random('1402-'+k).sample(range(start,n),3)
  for i,r in a[k].items():
   if 'tokens' not in r:continue
   raw=r.get('raw',r['output'])
   if i==start or i in sel:cases.append(dict(arm=arm,task=k,index=i,selection='fixed' if i==start else 'seed1402',raw=raw))
   if k=='free':blind.append(dict(item=hashlib.sha256(f'1402/{arm}/{i}'.encode()).hexdigest(),prompt=r['prompt'],records=r['records'],raw=raw))
  if len(a[k])!=n-start:continue
  rows=[a[k][i] for i in range(start,n)]
  acc=parsed=early=length=repeat=short=''
  if 'correct' in rows[0]:
   v=np.array([float(r['correct']) for r in rows]);hits[arm,k]=v;acc=v.mean()
  if 'tokens' in rows[0]:
   if 'pred' in rows[0]:parsed=np.mean([bool(r['pred']) for r in rows])
   early=np.mean([r.get('finish',r['stop']) in ('eos','stop') for r in rows])
   length=np.mean([len(r['tokens']) for r in rows]);short=sum(len(r['tokens'])<4 for r in rows)
   v=[rep(r['tokens']) for r in rows if len(r['tokens'])>=4];repeat=np.mean(v) if v else ''
  metrics.append(dict(arm=arm,task=k,n=len(rows),accuracy=acc,parsed=parsed,eos_before_cap=early,generated_tokens=length,rep4=repeat,under4=short))
write('index',man);write('metrics',metrics);write('cases',cases);write('blind',sorted(blind,key=lambda r:r['item']))
ci=[]
for (arm,k),v in hits.items():
 for method in ['kl','grpo']:
  if arm==method or (method,k) not in hits:continue
  d=hits[method,k]-v
  rng=np.random.default_rng(1402)
  sims=np.concatenate([rng.choice(d,size=(100,len(d))).mean(1) for _ in range(100)])
  lo,hi=np.quantile(sims,[.025,.975]);ci.append(dict(task=k,method=method,against=arm,n=len(d),gain=int(sum(d>0)),loss=int(sum(d<0)),delta=d.mean(),lo=lo,hi=hi))
write('paired',ci)
if len(man)==9 and all(r['verified'] for r in man):
 write('main',[dict(arm=arm,**{r['task']+'_'+k:r[k] for r in metrics if r['arm']==arm for k in ['accuracy','parsed','rep4','eos_before_cap','generated_tokens'] if r[k]!=''}) for arm in arms])
