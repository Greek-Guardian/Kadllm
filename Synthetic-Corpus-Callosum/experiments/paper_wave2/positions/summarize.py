"""按验证文章配对；每次在各来源内等量重抽文章，汇总后用位置数加权。"""
import json,sys
from pathlib import Path
import numpy as np

def compare(x,y,key):
    a,b=[json.loads(Path(p).read_text()) for p in (x,y)]
    r,s=a['rows'],b['rows']
    assert len(r)==len(s)==120 and all((i['source'],i['index'],i['groups'][key][1])==(j['source'],j['index'],j['groups'][key][1]) for i,j in zip(r,s))
    rng=np.random.default_rng(811)
    idx=np.concatenate([rng.choice(g,(5000,len(g))) for k in sorted({v['source'] for v in r}) for g in [[i for i,v in enumerate(r) if v['source']==k]]],axis=1)
    u,n=np.array([v['groups'][key] for v in r]).T
    z=np.array([v['groups'][key][0] for v in s])
    if not n.sum():return dict(group=key,n=0)
    denom=n[idx].sum(1)
    diff=(z-u)[idx].sum(1)[denom>0]/denom[denom>0]
    return dict(group=key,n=int(n.sum()),base=u.sum()/n.sum(),arm=z.sum()/n.sum(),delta=(z-u).sum()/n.sum(),ci=np.percentile(diff,[2.5,97.5]).tolist(),seconds=[a['seconds'],b['seconds']],steps=[a['step'],b['step']])

if __name__=='__main__':
    for k in json.loads(Path(sys.argv[1]).read_text())['rows'][0]['groups']:
        print(json.dumps(compare(sys.argv[1],sys.argv[2],k)))
