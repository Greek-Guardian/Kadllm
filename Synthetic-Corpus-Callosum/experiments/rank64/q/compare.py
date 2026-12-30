"""Predictions are frozen before opening any references."""
import sys,json,hashlib,collections
from pathlib import Path
root,ref=map(Path,sys.argv[1:])
seen=set();stats=collections.Counter();anchors=[];diff=[]
for file in sorted(root.glob('*.out')):
 for line in file.read_text().splitlines():
  r=json.loads(line);name=r['id'];assert name not in seen;seen.add(name)
  p=ref/(name.removeprefix('pilot')+'.json')
  assert hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.sha').read_text()
  old=json.loads(p.read_text())
  full,uv=old['results'];assert uv['arm']=='uv64'
  assert len(r['calls'])==36 and min(r['calls'])==max(r['calls']) and min(r['calls'])>=len(r['tokens'])
  if name.startswith('pilot'):
   anchors.append([r['checks'],r['controls']])
   assert len(r['checks'])==8 and max(r['checks'])<=.08
   continue
  t=old['task'];stats[t]+=1
  stats[t+'_same_uv']+=r['tokens']==uv['tokens']
  stats[t+'_same_full']+=r['tokens']==full['tokens']
  if r['tokens']!=uv['tokens']:diff.append(name)
assert len(seen)==520 and len(anchors)==8 and stats['gsm8k']==stats['squad']==256
print(json.dumps(dict(stats=stats,changed=diff,pilot=anchors),indent=2))
