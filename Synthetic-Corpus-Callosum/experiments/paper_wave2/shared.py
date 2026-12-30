from settings import *
import sys,time
import torch,torch.distributed as dist,numpy as np
from models import load,truncate,aligned
from plans import unpack_row
from arch_helpers import layers
from torch import nn
hold=sys.argv[1]
assert hold in EDGES
edges=[k for k in EDGES if k!=hold]
folder=ROOT/'wave2/shared'/hold
folder.mkdir(exist_ok=True,parents=True)
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dev=torch.device('cuda',rank)
dist.init_process_group('nccl',device_id=dev)
assert dist.get_world_size()==8
def log(**kw):
 if rank==0:
  line=json.dumps(dict(time=time.time(),**kw))
  print(line,flush=True)
  with (folder/'events.jsonl').open('a') as f:f.write(line+'\n')
cfg=dict(edges=edges,held=hold,cuts=CUT,width=1024,batch_per_edge=8,steps=5000,seed=1402,source={k:sha(ROOT/'plans'/k/'manifest.json') for k in edges},lr=1e-4,warmup=64)
log(event='loading',config=cfg)
donors={};readers={};caps={};dim={}
for tag in MODELS:
 d,_=load(tag,dev);truncate(d,CUT[tag]+1);donors[tag]=d
 readers[tag]=load(tag,dev)
 m,h=readers[tag];dim[tag]=m.config.hidden_size
 def cap(_m,args,kwargs,key=tag):caps[key]=args[0].detach()
 m.layers[CUT[tag]+1].register_forward_pre_hook(cap,with_kwargs=True)
 log(event='loaded',tag=tag)
torch.manual_seed(1402)
enc=nn.ModuleDict({a:nn.Linear(dim[a],1024,bias=False) for a in MODELS}).to(dev)
dec=nn.ModuleDict({b:nn.Linear(1024,dim[b]) for b in MODELS}).to(dev)
params=list(enc.parameters())+[m.weight for m in dec.values()]
bias=[m.bias for m in dec.values()]
opt=torch.optim.AdamW([dict(params=params,weight_decay=.01),dict(params=bias,weight_decay=0.)],lr=1e-4,fused=True)
params=params+bias if len(params)==6 else list(enc.parameters())+list(dec.parameters())
assert len(params)==9
@torch.no_grad()
def features(edge,i):
 a,b=edge
 ids,p=unpack_row(ROOT/'plans'/edge/f'{i//32:05d}.bin',i%32)
 rx,head=readers[b]
 y=rx(input_ids=torch.tensor([ids],device=dev),use_cache=False).last_hidden_state
 before=caps[b]
 x=aligned(donors[a],[p],a)[0][None]
 pairs=[int(v) for _,v in p.pairs if int(v)<len(ids)-1]
 assert len(pairs)>=16
 pos=torch.tensor([pairs[i] for i in np.linspace(0,len(pairs)-1,16,dtype=int)],device=dev)
 return x.float(),before,pos,head(y[:,pos]).float()
def suffix(b,h,pos):
 rx,head=readers[b]
 with layers(rx,CUT[b]+1,None):y=rx(inputs_embeds=h,use_cache=False).last_hidden_state
 return head(y[:,pos]).float()
start=0
state=folder/'latest.pt'
if state.exists():
 c=torch.load(state,weights_only=True,map_location='cpu')
 assert c['config']==cfg
 start=c['step'];opt.load_state_dict(c['optimizer'])
 enc.load_state_dict(c['enc']);dec.load_state_dict(c['dec'])
 centers={a:x.to(dev) for a,x in c['centers'].items()}
else:
 xs={a:[] for a in MODELS};ys={a:[] for a in MODELS}
 for edge in edges:
  a,b=edge
  for i in range(rank,64,8):
   x,y,p,z=features(edge,i)
   if i==rank:assert torch.equal(suffix(b,y,p),z),edge
   xs[a].append(x[:,p].mean(1));ys[b].append(y[:,p].float().mean(1))
 centers={}
 for a in MODELS:
  centers[a]=torch.cat(xs[a]).mean(0)
  dist.all_reduce(centers[a]);centers[a]/=8
  with torch.no_grad():
   dec[a].bias.copy_(torch.cat(ys[a]).mean(0));dist.all_reduce(dec[a].bias);dec[a].bias.div_(8)
for par in params:dist.broadcast(par.data,0)
assert [g['weight_decay'] for g in opt.param_groups]==[.01,0.]
log(event='ready',step=start,wd=[.01,0.])
def save(step):
 if rank:return
 raw=dict(config=cfg,step=step,enc=enc.state_dict(),dec=dec.state_dict(),centers=centers,optimizer=opt.state_dict())
 tmp=folder/'tmp.pt';torch.save(raw,tmp);tmp.replace(state)
 if step in (32,512,1000,2500,5000):
  raw.pop('optimizer')
  torch.save(raw,tmp);tmp.replace(folder/f'joint-{step}.pt')
  a,b=hold
  w=dec[b].weight.detach()@enc[a].weight.detach()
  torch.save(dict(step=step,config=dict(cuts=[CUT[a],CUT[b]],held=hold),bridge={'linear.weight':w.cpu(),'linear.bias':(dec[b].bias.detach()-w@centers[a]).cpu()}),tmp)
  tmp.replace(folder/f'held-{step}.pt')
for step in range(start+1,5001):
 t=time.time();opt.zero_grad();losses=[]
 for edge in edges:
  a,b=edge
  x,y,pos,teacher=features(edge,64+8*(step-1)+rank)
  h=dec[b](enc[a](x-centers[a])).bfloat16()
  lp=teacher.log_softmax(-1)
  loss=(lp.exp()*(lp-suffix(b,h,pos).log_softmax(-1))).sum(-1).mean()
  (loss/5).backward();losses.append(loss.detach())
 for par in params:
  dist.all_reduce(par.grad);par.grad.div_(8)
 norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
 lr=1e-4*min(step/64,1.)
 for g in opt.param_groups:g['lr']=lr
 opt.step()
 if step<=5 or step%8==0:
  vals=torch.stack(losses);dist.all_reduce(vals)
  log(event='step',step=step,kl=dict(zip(edges,(vals/8).tolist())),lr=lr,grad=float(norm),sec=time.time()-t)
 if step in (1,32,1000,2500,5000) or step%64==0:save(step)
dist.barrier();dist.destroy_process_group()
