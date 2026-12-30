import json,re,hashlib,decimal,string,csv
from pathlib import Path as P
import numpy as np
d=P('fiber/quv64')
data=json.load(open('inputs.json'))
sig=json.load(open(d/'approved.json'))['sig']
files=[f for p in d.glob('formal-*.log') for f in re.findall(r'^(?:done|skip) (\S+json)',p.read_text(),re.M)]
assert len(set(files))==512
def norm(x):return ' '.join(re.sub(r'\b(a|an|the)\b',' ',x.lower().translate(str.maketrans('','',string.punctuation))).split())
def alt(task,gold,s):
 s=re.split(r'\n(?:Passage|Question):',s)[0]
 m=re.search(r'#{3,}[ \t]*'+(r'(-?\d[\d,]*(?:\.\d+)?)' if task=='gsm8k' else r'([^\n]+)'),s)
 if not m:return [0,0]
 v=m[1].strip()
 return [1,int(decimal.Decimal(v.replace(',',''))==decimal.Decimal(str(gold)) if task=='gsm8k' else any(norm(v)==norm(g) for g in gold))]
out=[]
for f in sorted(set(files)):
 p=P(f);assert hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.sha').read_text()
 x=json.load(open(f));assert x['sig']==sig and [a['arm'] for a in x['results']]==['full','uv64']
 task=x['task'];gold=data[task][x['i']][2]
 out.append([task,x['g'],*[e for r in x['results'] for e in [int(bool(r['pred'])),int(r['correct']),*alt(task,gold,r['raw'])]]])
with open('q29/pairs.csv','w') as f:csv.writer(f).writerows(out)
for t in ['gsm8k','squad']:
 a=np.array([x[2:] for x in out if x[0]==t]);assert a.shape==(256,8) and len(set(x[1] for x in out if x[0]==t))==256
 w=np.random.default_rng(1221).multinomial(256,[1/256]*256,10000)
 for k in [1,3]:
  u,v=a[:,k],a[:,k+4];print(t,k,'coverage',a[:,[k-1,k+3]].sum(0),'acc',u.sum(),v.sum(),'pp',100*(v-u).mean(),np.percentile(w@(v-u)*100/256,[2.5,97.5]),'ratio',v.sum()/max(u.sum(),1))
