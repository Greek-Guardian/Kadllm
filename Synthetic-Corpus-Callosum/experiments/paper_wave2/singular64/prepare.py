import json,pathlib,hashlib
P=pathlib.Path
m=json.load(open('axis2102/meta.json'))
src=P('analog2049')
rows=[x for x in map(json.loads,open('b6real0014/input.jsonl')) if x['task']=='analogy']+list(map(json.loads,open(src/'input.jsonl')))
assert len(rows)==4480
keys=list(m)
for i in range(4):
 d=P('sv2102-'+str(i));d.mkdir(exist_ok=True)
 with (d/'input.jsonl').open('w') as f:
  for j,x in enumerate(rows):print(json.dumps(dict(x,index=j)),file=f)
 for k in ['lane','eval.py','post']:
  s=(src/k).read_text().replace('analog2049',str(d)).replace('3584','4480')
  if k=='post':s=s.replace('run build.py sha','run build.py sha meta.json')
  (d/k).write_text(s)
 for k in ['build.py','meta.json','score.py']:(d/k).write_bytes((P('axis2102')/k).read_bytes())
 group=keys[8*i:8*i+8]
 (d/'sha').write_text(''.join(m[k]['sha']+'  '+k+'.pt\n' for k in group))
 s=(src/'run').read_text().replace('analog2049',str(d)).replace('base native4 r2304 r1536 r1920 r2368 learn512-1536 learn512-1920',' '.join(group)).replace('test -e "$d/ready"','sha256sum -c "$d/sha"')
 (d/'run').write_text(s)
 (d/'start').write_text(f'bash {d}/run >{d}/dispatch.log 2>&1\n')
 print(d,group)
