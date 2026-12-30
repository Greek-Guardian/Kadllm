from data import *
from scoring import squad_score
r=sorted([x for j in [0,1] for x in map(json.loads,open(f'lane{j}.jsonl'))],key=lambda x:x['index'])
assert [x['index'] for x in r]==list(range(32,512))
assert all(x['sha']==M['bridge'] and x['gold']==A[x['index']][2] for x in r)
scores=[squad_score(x['gold'],x['text'].strip() or None) for x in r]
Path('report.json').write_text(json.dumps(dict(n=len(r),correct=sum(a for a,b in scores),f1=sum(b for a,b in scores)/480,parsed=sum(bool(x['text'].strip()) for x in r),length=sum(x['finish']=='length' for x in r),sha=M['bridge'])))
