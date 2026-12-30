from pathlib import Path
import statistics as st,json,tarfile
root=Path('b5br2semifresh1259')
report={}
for stage in ('solo', 'nameonly', 'joint', 'full', 'rsolo', 'rnameonly', 'rjoint', 'rfull'):
 for ix,name in enumerate(('color','digit')):
  a=[]
  for k in range(ix,8,2):
   r=list(map(json.loads,(root/f'{stage}-{k}.jsonl').open()))
   assert [x["seed"] for x in r]==list(range(31402+256*k,31402+256*(k+1)))
   a.extend(r)
  vs=[x['scores'] for x in a]
  good=[[v>0 if j.bit_count()%2==0 else v<0 for j,v in enumerate(row)] for row in vs]
  report[stage+'-'+name]=dict(n=len(a),all8=sum(all(r) for r in good),correct=[sum(c) for c in zip(*good)],means=[st.mean(c) for c in zip(*vs)])
print(json.dumps(report))
with tarfile.open(root/'evidence.tgz','w:gz') as t:
 for p in [Path('b5pair0856'),*root.glob('*.jsonl'),root/'run',root/'report.py',root/'probe.py']:t.add(p)
