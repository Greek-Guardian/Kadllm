"""从同一份 inputs.json 重建题组 SHA，与 D1876 已归档逐题表连接。"""
import hashlib,json,sys,csv
from pathlib import Path as P
d=json.load(open(sys.argv[1]))
if len(sys.argv)>3:
 assert hashlib.sha256(P(sys.argv[3]).read_bytes()).hexdigest()==d['files']['inputs.json']
 inp=json.load(open(sys.argv[3]))
 keys={(t,str(i)):hashlib.sha256((inp[t][i][4] or inp[t][i][1]).encode()).hexdigest() for t,v in d['held'].items() for i in v}
else:keys={}
rows=list(csv.reader(open(sys.argv[2])))
for t,v in d['held'].items():
 x={g:(int(a),int(b)) for task,g,_,a,_,_,_,b,_,_ in rows if task==t}
 assert len(x)==256
 if keys:assert {keys[t,str(i)] for i in v}==set(x)
 drop={i for src in d['out'].values() for task,k,i,n,l,*_ in src['matches'] if task==t and l>=8 and i in v}
 if keys:
  print(t,'drop',sorted(drop),sorted(keys[t,str(i)] for i in drop))
  for i in drop:x.pop(keys[t,str(i)])
 else:
  skip=json.load(open(P(__file__).with_name('skip.json')))[t]
  assert len(skip)==len(drop)
  for g in skip:x.pop(g)
 print(t,len(x),'full and r64',*[sum(r)/len(x) for r in zip(*x.values())])
