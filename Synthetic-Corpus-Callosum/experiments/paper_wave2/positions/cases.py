import json,re,collections
from transformers import AutoTokenizer
from common_endpoints import Alignment,intersect_ends
a,b=[AutoTokenizer.from_pretrained('cross-family-assets/'+n) for n in ['Llama-3.2-3B','Qwen3.5-4B-Base']]
al=Alignment(a,b)
rows=[json.loads(x) for x in open('b6/grpo.jsonl')]
m={(r['family'],r['task']):r['output'].strip()==r['gold'] for r in rows}
from functools import lru_cache
@lru_cache(50000)
def enc(t):return a.encode(t,add_special_tokens=False)
by=collections.defaultdict(collections.Counter)
for r in rows:
    typ,j,f,c=r['task'].split('-')
    if f!='1' or c!='change':continue
    t=r['prompt'];gold=r['gold']
    ids=b.encode(t,add_special_tokens=False);aa=enc(t)
    bp=[al.bbytes[i] for i in ids];ap=[al.abytes[i] for i in aa]
    ends={k:i for i,k in intersect_ends(ap,bp)}
    start=t.rindex('\n\n')+2
    lo=t.index("'"+gold+"'",start)+1
    hi=lo+len(gold)
    assert t.isascii() and len(gold)==3
    off=0;pat=[];unst=0
    for k,p in enumerate(bp):
        prev=off;off+=len(p)
        if off<=start:continue
        u=k not in ends or enc(t[:off])!=aa[:ends[k]+1]
        unst+=u
        if off>lo and prev<hi:pat.append((p.decode(),int(u)))
    direct=m[r['family'],typ+'-'+j+'-1-none']
    ok=r['output'].strip()==gold
    z=by[typ,''.join(str(x[1]) for x in pat)]
    z.update(n=1,correct=int(ok),direct=int(direct),changed=int(ok and direct),unst=unst)
print(dict(by))
for x in ['01','001','111','100','101','808','中国','北京','Alice','Mary','Mike','Emma','Catherine']:
    t='Label: '+x+'.'
    ids=b.encode(t,add_special_tokens=False);p=al.plan(ids)
    print(x,[al.abytes[i] for i in enc(t)],[al.bbytes[i] for i in ids],sorted(set(range(len(ids)))-{j for i,j in p.pairs}))
