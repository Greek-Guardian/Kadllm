"""Frozen affine KL distillation on precomputed native byte-prefix plans."""
from settings import *
import json,sys,time,math
import numpy as np
import torch,torch.distributed as dist
from arch_helpers import layers
from models import load,truncate,aligned,alignment
from plans import unpack_row
def main():
 edge=sys.argv[1];smoke=len(sys.argv)>2 and sys.argv[2]=='smoke';a,b=edge
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
 dist.init_process_group('nccl',device_id=dev);world=dist.get_world_size();assert world==(1 if smoke else BATCH)
 folder=ROOT/('smoke' if smoke else 'runs')/edge;folder.mkdir(exist_ok=True,parents=True)
 paths=ROOT/('smoke-plans' if smoke else 'plans')/edge
 torch.manual_seed(811);donor,_=load(a,dev);rx,head=load(b,dev);truncate(donor,CUT[a]+1)
 layer=rx.layers[CUT[b]+1];ctx={}
 def cap(_m,args,kwargs):ctx['before']=args[0].detach()
 layer.register_forward_pre_hook(cap,with_kwargs=True)
 linear=torch.nn.Linear(donor.config.hidden_size,rx.config.hidden_size,device=dev,dtype=torch.float32)
 opt=torch.optim.AdamW([{'params':[linear.weight],'weight_decay':.01},{'params':[linear.bias],'weight_decay':0.0}],lr=1e-4,fused=True)
 from torch.nn.parallel import DistributedDataParallel as DDP
 ddp=DDP(linear,device_ids=[rank]);state=folder/'latest.pt';start=0;source=sha(paths/'manifest.json')
 cfg=dict(models=[MODELS[a],MODELS[b]],cuts=[CUT[a],CUT[b]],source=source,batch=world,seed=811,max_tokens=128,calibration='ridge centered, 64 examples, 16 endpoints each',supervised_positions=16)
 def log(**x):
  if rank==0:
   record=dict(time=time.time(),**x);print(json.dumps(record),flush=True)
   with (folder/'events.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
 def item(idx):
  loc=paths/f'{idx//32:05d}.bin'
  while not loc.exists():
   if (paths/'FAILED').exists():raise RuntimeError((paths/'FAILED').read_text())
   time.sleep(.2)
  return unpack_row(loc,idx%32)
 def features(row):
  ids,plan=row
  with torch.no_grad():
   x=torch.tensor(ids,device=dev).reshape(1,-1)
   y=rx(input_ids=x,use_cache=False).last_hidden_state;before=ctx['before']
   feat=aligned(donor,[plan],a)[0].unsqueeze(0)
   pairs=[int(v) for _,v in plan.pairs if int(v)<len(ids)-1];assert len(pairs)>=16
   pos=torch.tensor([pairs[i] for i in np.linspace(0,len(pairs)-1,16,dtype=int)],device=dev)
   logits=head(y[:,pos]).float()
   return feat,before,pos,logits
 def suffix(h,pos):
  with layers(rx,CUT[b]+1,None):y=rx(inputs_embeds=h,use_cache=False).last_hidden_state
  return head(y[:,pos]).float()
 def save(step):
  if rank: return
  raw=dict(step=step,config=cfg,bridge={'linear.'+k:v.detach().cpu() for k,v in linear.state_dict().items()},optimizer=opt.state_dict(),phase='kl',source=source)
  tmp=folder/'latest.tmp';torch.save(raw,tmp);tmp.replace(state)
  if step in (0,32,1000,2500,5000):
   dest=folder/f'kl-{step:04d}.pt';tmp=dest.with_suffix('.tmp');torch.save({k:v for k,v in raw.items() if k!='optimizer'},tmp);tmp.replace(dest)
 if state.exists() and not smoke:
  ck=torch.load(state,map_location='cpu',weights_only=True);assert ck['source']==source and ck['config']==cfg
  linear.load_state_dict({k.removeprefix('linear.'):v for k,v in ck['bridge'].items()});opt.load_state_dict(ck['optimizer']);start=ck['step']
 else:
  # Identical ridge calibration IDs for all edges. Gather by deterministic rank order.
  xs=[];ys=[]
  for idx in range(rank,8 if smoke else 64,world):
   x,y,pos,teacher=features(item(idx));xs.append(x[0,pos].float());ys.append(y[0,pos].float())
   if idx==rank:
    oracle=suffix(y,pos); gap=(oracle-teacher).abs().max().item(); assert torch.equal(oracle,teacher),(edge,gap)
    if a=='Q':
     _,plan=item(idx);j=int(pos[-1]);v=int(plan.at_b[j]);history=[]
     while v>=0:history.append(int(plan.ids[v]));v=int(plan.parents[v])
     ref=donor(input_ids=torch.tensor([history[::-1]],device=dev),use_cache=False).last_hidden_state[0,-1]
     cos=torch.nn.functional.cosine_similarity(ref.float(),x[0,j].float(),dim=0).item();assert cos>.9999,(edge,cos)
     log(event='hybrid_prefix_oracle',cosine=cos,max_abs=float((ref-x[0,j]).abs().max()),writeback_max_abs=gap)
  x=torch.cat(xs);y=torch.cat(ys);xx=[torch.empty_like(x) for _ in range(world)];yy=[torch.empty_like(y) for _ in range(world)]
  dist.all_gather(xx,x);dist.all_gather(yy,y);x=torch.cat(xx);y=torch.cat(yy)
  with torch.no_grad():
   xm=x.mean(0);ym=y.mean(0);x-=xm;y-=ym;k=x@x.T;lam=k.diagonal().mean()*.01;k.diagonal().add_(lam);w=torch.linalg.solve(k,y).T@x;linear.weight.copy_(w);linear.bias.copy_(ym-w@xm)
  save(0)
 assert [g['weight_decay'] for g in opt.param_groups]==[.01,0.]
 log(event='ready',edge=edge,cfg=cfg,start=start,wd=[g['weight_decay'] for g in opt.param_groups],devices=world)
 for step in range(start+1,2 if smoke else STEPS+1):
  ts=time.time();x,y,pos,teacher=features(item(64+(step-1)*world+rank));h=ddp(x.float()).bfloat16();z=suffix(h,pos)
  lp=teacher.log_softmax(-1);loss=(lp.exp()*(lp-z.log_softmax(-1))).sum(-1).mean()
  opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(linear.parameters(),1.,error_if_nonfinite=True)
  lr=1e-4*min(step/64,1.);opt.param_groups[0]['lr']=opt.param_groups[1]['lr']=lr
  before=linear.weight.detach().clone() if step in (1,2) else None;opt.step();dist.all_reduce(loss.detach());delta=None if before is None else float((linear.weight-before).norm());assert delta is None or delta>0
  if step<=4 or step%16==0 or step==STEPS:log(event='step',step=step,loss=float(loss/world),lr=lr,grad=float(norm),weight_delta=delta,sec=time.time()-ts)
  if step%64==0 or step in (1,32,1000,2500,5000):save(step)
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
