import subprocess,hashlib,json,numpy as np
from tokenizers import Tokenizer
from pathlib import Path as P
T=Tokenizer.from_file('models/Qwen3.5-4B-Base/tokenizer.json')
p=P('inputs.json')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='4b2a2765a61908bd51a71180e3bcf8839e59c90ddf947e26421cb17d1f2d670a'
data=json.loads(p.read_text())
def ids(s):return T.encode(s,add_special_tokens=False).ids
Q=[];A=[]
for task in ['gsm8k','squad']:
 seen=set();eligible=0
 for i,(k,q,g,s,c) in enumerate(data[task]):
  if (c or q) in seen:continue
  seen.add(c or q)
  if len(ids(s))>1152:continue
  eligible+=1
  if eligible<=64:continue
  for kind,v in [('question',q),('context',c)]:
   if not v:continue
   for start in ['',' ']:
    x=ids(start+v)
    A.append((task,i,kind,len(x)))
    Q.append(str(len(x))+' '+' '.join(map(str,x)))
  if len(set(j for t,j,*_ in A if t==task))==256:break
P('../laudit64').mkdir(exist_ok=True)
work=P('../laudit64')
np.asarray([i for x in open('long-relay-data.jsonl') if (r:=json.loads(x))['split']=='val' for i in r['ids']],dtype='<i4').tofile(work/'val.bin')
D=P('single-pass-v1/Qwen3.5-4B-Base/stream')
M=json.load(open(D/'exact-manifest.json'))
files=sorted(D.glob('*.bin'))
for p in files:assert hashlib.sha256(p.read_bytes()).hexdigest()==M[p.stem]['sha256']
files.append(work/'val.bin')
z=subprocess.check_output([work/'scan',*files],input='\n'.join(Q),text=True)
H=[list(map(int,line.split())) for line in z.splitlines()]
assert len(H)==7 and all(len(r)==len(A) for r in H)
import csv
with open(work/'matches.csv','w') as f:
 w=csv.writer(f);w.writerow(['task','id','field','length']+[p.stem for p in files]);w.writerows(zip(*zip(*A),*H))
print('ok',len(A))
