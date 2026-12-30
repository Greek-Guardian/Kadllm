from common_endpoints import Plan
from functools import lru_cache

@lru_cache(maxsize=262144)
def sub(al,z):
    if z==al.b.eos_token_id:return (al.a.eos_token_id,)
    raw=al.bbytes[z]
    try:ids=al.encode_prefix(raw)
    except UnicodeDecodeError:
        if not hasattr(al,'inverse_bytes'):al.inverse_bytes={s[0]:k for k,s in al.abytes.items() if len(s)==1}
        ids=[al.inverse_bytes[c] for c in raw]
    assert ids and b''.join(al.abytes[i] for i in ids)==raw
    return tuple(ids)

def piece_plan(al,seq):
    ids=[];ends=[]
    for token in seq:
        ids.extend(sub(al,int(token)));ends.append(len(ids)-1)
    n=len(ids)
    return Plan(ids,list(range(-1,n-1)),list(range(n)),ends,[])

def diagnostics(pair,ids,plan,stable,valid,groups,native):
    # 同一 W,b 下交叉替换历史和当前的输入状态，后段从头按因果顺序重算。
    import torch
    from cross_family_grid import layers
    from objective import values
    with layers(pair.b,0,pair.j+1,False):
        orig=pair.b(ids,use_cache=False).last_hidden_state
    states={'B':orig,'R':pair.m(pair.aligned_plans([plan])),
            'P':pair.m(pair.aligned_plans([piece_plan(pair.aln,ids[0].tolist())]))}
    out={}
    for group in ('digit_next_other','stable','other'):
        pos=groups[group]
        if not pos:continue
        j=pos[len(pos)//2]
        if j<1:continue
        paths=[(a,b) for a in states for b in states]
        h=torch.cat([torch.cat((states[a][:,:j],states[b][:,j:j+1]),1) for a,b in paths])
        y=pair.hidden(h)[:,-1]
        v=values(pair.head,y,native[j:j+1].expand(len(paths),-1))
        assert torch.isfinite(v).all()
        out[group]=dict(position=j,kl={a+b:float(x) for (a,b),x in zip(paths,v)})
    return out
