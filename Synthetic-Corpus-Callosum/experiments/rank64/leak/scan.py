"""CPU 只读检测。工作目录同 Qwenlet 重训根目录。只输出索引和哈希。"""
import collections as c, hashlib, json, re, sys, unicodedata
from pathlib import Path as P
import numpy as np
from tokenizers import Tokenizer
def digest(f):
 h=hashlib.sha256()
 with open(f,'rb') as fd:
  for block in iter(lambda:fd.read(1<<22),b''):h.update(block)
 return h.hexdigest()
files={}
for l in P('sec5uvq/files.sha').read_text().splitlines():
 sha,f=l.split()
 assert digest(f)==sha
 files[f]=sha
f=sys.argv[1]
assert digest(f)=='4b2a2765a61908bd51a71180e3bcf8839e59c90ddf947e26421cb17d1f2d670a'
files['inputs.json']=digest(f)
for f2 in ['best.pt','r64/latest.pt','Qwen3-4B-Base/tokenizer.json','train.py','recipe.py']:
 files[f2]=digest(f2)
assert files['best.pt'].startswith('2a034348c179') and files['r64/latest.pt'].startswith('7cfb0d2344a4')
tok=Tokenizer.from_file('Qwen3-4B-Base/tokenizer.json')
D=json.load(open(f))
def norm(s,mask=False):
 s=unicodedata.normalize('NFKC',s).casefold()
 return tuple(re.findall('[a-z]+|[0-9]+',re.sub('[0-9]+','0',s) if mask else s))
def select(t):
 seen=set();keep=[]
 for i,(_,q,g,p,ctx) in enumerate(D[t]):
  if (ctx or q) in seen:continue
  seen.add(ctx or q)
  if len(tok.encode(p,add_special_tokens=False).ids)<=1152:keep.append(i)
 assert len(keep)>=320
 return set(keep[64:320])
held={t:select(t) for t in ['gsm8k','squad']}
index=c.defaultdict(list);texts={}
for task,subset in held.items():
 for i,(_,q,g,p,ctx) in enumerate(D[task]):
  for label,s in [('q',q),('ctx',ctx),('q_masked',q if task=='gsm8k' else '')]:
   if not s:continue
   k=task,label,i
   z=norm(s,label=='q_masked')
   texts[k]=z
   for off in range(max(len(z)-4,1)):index[label=='q_masked',z[off:off+5]].append((k,off))
assert min(map(len,texts.values()))>0
short={mask:{len(v) for k,v in texts.items() if (k[1]=='q_masked')==mask and len(v)<5} for mask in [True,False]}
out={}
def run(source,rows):
 best={};n=0
 for r,ids in enumerate(rows):
  n+=1
  text=tok.decode(list(ids),skip_special_tokens=False)
  for mask in (False,True):
   z=norm(text,mask)
   for size in short[mask]|{5}:
    for off in range(len(z)-size+1):
     matches=index.get((mask,z[off:off+size]))
     if not matches:continue
     for k,start in matches:
      a=texts[k];l=size
      while start+l<len(a) and off+l<len(z) and z[off+l]==a[start+l]:l+=1
      if l>best.get(k,(0,))[0]:best[k]=(l,r,start,off)
 out[source]=dict(rows=n,matches=[[*k,len(texts[k]),*v] for k,v in sorted(best.items())])
 print(source,n,len(best),flush=True)
for s in json.load(open('heavy-relay-corpus/READY.json')):
 f='heavy-relay-corpus/'+s['source']+'.npy'
 assert files[f]==s['window_sha256']
 arr=np.load(f,mmap_mode='r')
 assert arr.shape[1]==512
 run(s['source'],arr)
run('val',[d['ids'] for d in map(json.loads,open('long-relay-data.jsonl')) if d['split']=='val'])
with open(sys.argv[2],'x') as fh:json.dump(dict(files=files,held={k:sorted(v) for k,v in held.items()},out=out),fh,sort_keys=True)
