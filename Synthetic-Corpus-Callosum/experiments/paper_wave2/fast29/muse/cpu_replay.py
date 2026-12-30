import sys,json,time,torch
from train import load,suffix,inputs,chunked,batches
from pipeline import pairs
from fused_head import projected
import hashlib
name=sys.argv[1]
s=torch.load(name+'/latest.pt',weights_only=True,map_location='cpu')
c=s['config']
it=batches(c,'train',0,2,0)
rows=[next(it) for _ in range(2)]
print('data',hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),flush=True)
print(s['step'],[len(r['donor']) for r in rows])
a,h=load(c['donor']);del h
a.layers=a.layers[:c['i']];a.norm=torch.nn.Identity()
b,head=load(c['reader'])
print('loaded')
def trial(mode):
 m=torch.nn.Linear(a.config.hidden_size,b.config.hidden_size)
 m.load_state_dict(s['bridge'])
 import copy
 o=torch.optim.AdamW([dict(params=[m.weight]),dict(params=[m.bias])])
 o.load_state_dict(copy.deepcopy(s['optimizer']))
 assert [g['weight_decay'] for g in o.param_groups]==[.01,0]
 losses=[]
 n=sum(len(r['valid']) for r in rows)
 start=time.perf_counter()
 seq=pairs(a,b,rows) if mode.startswith("pipe") else (inputs(a,b,r,b.device) for r in rows)
 for row,(x,y) in zip(rows,seq,strict=True):
  with suffix(b,c['j']):
   z=b(inputs_embeds=m(x).to(y.dtype),use_cache=False).last_hidden_state
   loss=(projected if "64" in mode else chunked)(head,z,y,torch.tensor(row['valid']),getattr(b.config,'final_logit_softcapping',None),c['chunk'],n,getattr(b.config,'output_multiplier',None),**({'back16':True} if 'back16' in mode else {}))
  losses.append(loss.detach().clone())
  print(mode,loss.item(),time.perf_counter()-start)
 g=[p.grad.clone() for p in m.parameters()]
 torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
 o.step()
 return losses+g+list(m.parameters())+[o.state[p][k] for p in m.parameters() for k in ('exp_avg','exp_avg_sq','step')]
torch.use_deterministic_algorithms(True)
a0=trial('ref')
for mode in ('repeat','pipe','64','pipe64','pipe64back16'):
 b0=trial(mode)
 matches=[torch.equal(x,y) and bool(torch.isfinite(x).all()) for x,y in zip(a0,b0,strict=True)]
 print(mode,'loss/gradient/parameter/AdamW',matches)
 print(mode,'maxdiff',[(x-y).abs().max().item() for x,y in zip(a0,b0,strict=True)])
