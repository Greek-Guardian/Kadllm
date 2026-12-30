import torch,json,sys,random,hashlib
from pathlib import Path
from types import SimpleNamespace
from models import load,alignment,truncate
from arch_helpers import branch_forward
from client import Actor
torch.set_grad_enabled(False)
lane=int(sys.argv[1])
dev=torch.device('cuda',0)
p=Path('d14-r8/grpo/step-0512.pt')
sha=hashlib.sha256(p.read_bytes()).hexdigest()
assert sha.startswith('78e9a69c36f1')
w=torch.load(p,weights_only=True,map_location='cpu')['bridge']
W=w['linear.weight'].float().to(dev);b=w['linear.bias'].float().to(dev)
A,_=load('L',dev);truncate(A,14)
B,head=load('Q',dev);truncate(B,8)
align=alignment('L','Q')
actor=Actor(SimpleNamespace(dev=dev,B=B,head=head),8)
def score(z):
 out=actor(inputs_embeds=z.bfloat16()).last_hidden_state[:,0]
 actor.conn.send_bytes(b'')
 assert actor.conn.recv_bytes()==b'END'
 return out
for stage in ('solo', 'nameonly', 'joint', 'full', 'rsolo', 'rnameonly', 'rjoint', 'rfull'):
 path=Path(f'b5br2semifresh1259/{stage}-{lane}.jsonl')
 start=sum(1 for _ in path.open()) if path.exists() else 0
 with path.open('a',buffering=1) as f:
  for i in range(start,256):
   seed=31402+lane*256+i
   rng=random.Random(seed)
   names=rng.sample('Alice Bob David Tom John Emma Rose Jack Mary Ben Kate James Paul Anne Mark Mike'.split(),4)
   names=rng.sample([n for n in 'Alice Bob David Tom John Emma Rose Jack Mary Ben Kate James Paul Anne Mark Mike'.split() if len(align.b.encode(' '+n,add_special_tokens=False))==1],4)
   values=rng.sample(('red blue green white black brown pink yellow' if lane%2==0 else '1 2 3 4 5 6 7 8').split(),4)
   q=rng.randrange(4);h=(q+1)%4
   keys=rng.sample(list('ABCDEFGH'),4)
   order=rng.sample(range(4),4)
   def world(swap):
    v=values.copy()
    entities=names.copy()
    if swap&1:entities[q],entities[h]=entities[h],entities[q]
    if swap&2:v[q],v[h]=v[h],v[q]
    first=' '.join(f'{a} owns box {y};' for a,y in zip(entities,keys))
    last=' '.join(f'Box {keys[u]} has the label {v[u]}.' for u in order)
    blocks=[first,last]
    ctx=' '.join(blocks[::-1] if stage.startswith('r') and stage!='replay' else blocks)
    base='Read the passage and answer with the label only.\nPassage: '+ctx+'\n'
    return base,f'{base}Question: What is the label on the box owned by {names[h if swap&4 else q]}?\nAnswer:'
   enc=lambda x:align.b.encode(x,add_special_tokens=False)
   rows=[world(k) for k in (0,1,2,4,3,5,6,7)]
   ids=[enc(r[1]) for r in rows]
   assert len(ids[0])==len(ids[1])
   j=len(enc(rows[0][0]))
   assert ids[0][j:]==ids[1][j:]
   y=[enc(' '+values[u]) for u in (q,h)]
   if lane%2:
    assert y[0][:-1]==y[1][:-1]
    ids=[x+y[0][:-1] for x in ids]
   else:assert all(len(t)==1 for t in y)
   assert all(enc(r[1]+' '+values[u])==x+[v[-1]] for r,x in zip(rows,ids) for u,v in zip((q,h),y))
   def donor(x):
    pl=align.plan(x)
    return branch_forward(A,[pl])[:,pl.at_b]
   a=torch.cat([donor(x) for x in (ids if stage.endswith("full") else ids[:4])]).float()
   z=a@W.T+b
   def locate(label):
    t=enc(' '+label)[-1]
    k=[k for k,v in enumerate(ids[0][:j]) if v==t]
    assert len(k)==1,(label,k)
    return k[0]
   ns=[locate(n) for n in names]
   vs=[locate(v) for v in values]
   assert [k for k in range(j) if ids[0][k]!=ids[1][k]]==sorted([ns[q],ns[h]])
   assert [k for k in range(len(ids[0])) if ids[0][k]!=ids[2][k]]==sorted([vs[q],vs[h]])
   who,=[k for k in range(len(ids[0])) if ids[0][k]!=ids[3][k]]
   assert who>=j
   x=z[0]
   parts=[[ns[q],ns[h]],[vs[q],vs[h]],[who]]
   if stage=='one':parts[0]=[ns[q]]
   if stage=='foil':parts[0]=[ns[h]]
   if stage=='suffix':parts[2]=list(range(who+1,len(ids[0])))
   if stage=='period':parts[1]=[vs[q]+1,vs[h]+1]
   # 姓名→动词→room或box→标识→标点，加入同一事实内的下游词元。
   key=stage[1:] if stage.startswith('r') else stage
   boundary=4
   assert all(align.b.decode([ids[0][n+boundary]]).strip()==';' for n in ns)
   offsets=[boundary] if key=='solo' else [0] if key=='nameonly' else [0,boundary]
   parts[0]=[n+t for n in (ns[q],ns[h]) for t in offsets]
   assert len(set(sum(parts,[])))==sum(map(len,parts))
   deltas=[]
   for idx,sl in enumerate(parts):
    d=z[idx+1,sl]-x[sl]
    if idx==0 and key in ('permuted','swapped','inverted'):
     boundary_delta=d[1::2]
     control={'permuted':boundary_delta.roll(17,-1),'swapped':boundary_delta.flip(0),'inverted':-boundary_delta}[key]
     control=control*boundary_delta.norm(dim=-1,keepdim=True)/control.norm(dim=-1,keepdim=True).clamp_min(1e-8)
     assert torch.allclose(boundary_delta.norm(dim=-1),control.norm(dim=-1),atol=1e-5)
     boundary_delta.copy_(control)
    deltas.append(d)
   def make(k):
    if stage.endswith('full'):return z[[0,1,2,4,3,5,6,7].index(k)]
    r=x.clone()
    for t,sl in enumerate(parts):
     if k&(1<<t):r[sl]+=deltas[t]
    return r
   scores=[]
   for offset in [0,4]:
    logits=score(torch.stack([make(k) for k in range(offset,offset+4)]))
    scores.extend((logits[:,y[0][-1]]-logits[:,y[1][-1]]).tolist())
   print(json.dumps(dict(seed=seed,stage=stage,sha=sha,prompts=rows,labels=y,positions=parts,scores=scores),allow_nan=False),file=f)
actor.close()
