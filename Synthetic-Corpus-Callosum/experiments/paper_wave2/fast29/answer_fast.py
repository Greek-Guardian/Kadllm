"""A800 shared-ID paired UV trainer. Run from the original training directory."""
import hashlib,json,os,time,copy,sys
from pathlib import Path as P
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from train import load,inputs,suffix,should_validate,BRIDGE_STEPS
from objective import values,chunked
from tiles import grouped
def sha(path):
 with open(path,'rb') as fp:
  h=hashlib.sha256()
  for block in iter(lambda:fp.read(1<<20),b''):h.update(block)
  return h.hexdigest()
def write(data,path):
 tmp=path.with_suffix('.writing')
 torch.save(data,tmp)
 tmp.replace(path)
def prepare(cfg):
 assert cfg['parent']==sha('p26answer/answer/bridge-11000.pt')
 assert cfg['uv_code']==sha('uv30run/uv.py')
 assert cfg['sha']==[P(k+'.sha').read_text() for k in ('train','val')]
 assert (cfg['batch'],cfg['chunk'],cfg['steps'],cfg['i'],cfg['j'],cfg['interval'])==(256,16,11000,16,32,64)
 d=P('p26answer')
 assert cfg['data_sha']==sha(d/'data.json')
 meta=json.loads((d/'data.json').read_text())
 assert meta['mask']==sha(d/'mask.npy') and meta['prefixes']==sha(d/'prefixes.jsonl')
 mask=np.load(d/'mask.npy').ravel()
 pref=[json.loads(x) for x in open(d/'prefixes.jsonl')]
 assert len(pref)==mask.sum()==25600 and len(mask)==256000
 index=mask.cumsum()-1
 train,val=[np.memmap(k+'.bin',mode='r',dtype='<u4').reshape(-1,512) for k in ('train','val')]
 assert len(train)==2560000 and len(val)>=256
 def row(pos,validation=False):
  answer=pos>=len(train)
  if answer:pos-=len(train)
  raw=(val if validation else train)[pos]
  ids=raw.tolist()
  valid=np.flatnonzero(raw<248044).tolist()
  if answer and mask[pos]:
   x=pref[index[pos]]
   ids=x['ids']
   cut=x['boundary']
   assert ids[cut-3:cut+1]==[248068,271,248069,271] and len(ids)>cut+1
   valid=list(range(len(ids)))
  assert valid
  return dict(reader=ids,donor=ids,ends=list(range(len(ids))),valid=valid)
 return row
if __name__!='__main__':raise ImportError('run via torchrun')
rank=int(os.environ['LOCAL_RANK']);which,lane=divmod(rank,4)
torch.cuda.set_device(rank)
dev=torch.device('cuda',rank)
dist.init_process_group('nccl')
assert dist.get_world_size()==8
dp=[dist.new_group(list(range(i,i+4))) for i in (0,4)][which]
pair=[dist.new_group([i,i+4]) for i in range(4)][lane]
def agree(ok):
 x=torch.tensor(int(ok),device=dev);dist.all_reduce(x,op=dist.ReduceOp.MIN)
 return bool(x)
def log(*args):
 if lane==0:print(time.strftime('%T'),r,*args,flush=True)
r=(64,256)[which]
out=P(f'uv30run/r{r}')
state=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
cfg=state['config'];start=state['step']
assert cfg==json.loads((out/'cfg.json').read_text()) and cfg['uv_rank']==r
sig=[None]*8;dist.all_gather_object(sig,(start,{k:v for k,v in cfg.items() if k not in ('uv_rank','init')}))
assert all(v==sig[0] for v in sig) and start>=64 and start+2<=cfg['steps']
row=prepare(cfg)
torch.use_deterministic_algorithms(True)
a,_=load(cfg['donor']);del _
a.layers=a.layers[:cfg['i']];a.norm=nn.Identity();a.to(dev)
b,head=load(cfg['reader']);b.to(dev);head.to(dev)
assert not getattr(b.config,'final_logit_softcapping',None) and head.bias is None
torch.manual_seed(cfg['seed'])
def restore(s):
 p=[nn.Parameter(s['bridge'][k].to(dev)) for k in ('left','right','bias')]
 opt=torch.optim.AdamW([dict(params=p[:2]),dict(params=p[2:])])
 opt.load_state_dict(copy.deepcopy(s['optimizer']))
 assert [g['weight_decay'] for g in opt.param_groups]==[.01,0.]
 assert len(opt.state)==3 and all(int(v['step'])==s['step'] for v in opt.state.values())
 return p,opt
def snapshot(arm,step):
 p,opt=arm
 return dict(config=cfg,step=step,optimizer=opt.state_dict(),bridge=dict(zip(('left','right','bias'),[t.detach() for t in p])))
def rows(number):
 return [row((number-1)*256+i) for i in range(lane,256,4)]
def frozen(q):return inputs(a,b,q,dev)
def shared(batch):
 for i in range(0,len(batch),2):
  qs=batch[i:i+2]
  if len(qs)==1 or len(qs[0]['reader'])!=len(qs[1]['reader']):
   yield from map(frozen,qs)
   continue
  x,y=frozen(qs[which])
  def exchange(v):
   z=v.new_empty((2,*v.shape[1:]))
   dist.all_gather_into_tensor(z,v.contiguous(),group=pair)
   return z.split(1)
  for hx,hy in zip(exchange(x.bfloat16()),exchange(y)):yield hx.float(),hy
def run(arm,batch,method,update=True):
 p,opt=arm
 dist.barrier();torch.cuda.synchronize();t=time.monotonic()
 torch.cuda.reset_peak_memory_stats()
 if update:
  opt.zero_grad(set_to_none=True)
  for g in opt.param_groups:g['lr']=cfg['lr']
 n=torch.tensor(sum(len(q['valid']) for q in batch),device=dev)
 dist.all_reduce(n,group=dp)
 total=torch.zeros((),device=dev)
 for q,(x,y) in zip(batch,shared(batch) if method else map(frozen,batch),strict=True):
  idx=torch.tensor(q['valid'],device=dev)
  with torch.set_grad_enabled(update),suffix(b,cfg['j']):
   u,v,bias=p
   z=b(inputs_embeds=((x@v.T)@u.T+bias).to(y.dtype),use_cache=False).last_hidden_state
   if not update:
    for j in idx.split(16):total+=values(head,z[0,j],y[0,j],None).sum()
   elif method in (0,16) or len(q['reader'])!=512:total+=chunked(head,z,y,idx,None,16,n)
   else:
    flag=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
     torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
     loss,g=grouped(head,z,y,idx,n,abs(method),method<0)
    finally:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flag
    z.backward(g);total+=loss
 dist.all_reduce(total,group=dp)
 assert torch.isfinite(total)
 if not update:return float(total/n),int(n)
 for w in p:dist.all_reduce(w.grad,group=dp)
 grads=[w.grad.clone() for w in p]
 norm=nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True)
 opt.step()
 torch.cuda.synchronize()
 dt=torch.tensor(time.monotonic()-t,device=dev)
 dist.all_reduce(dt,op=dist.ReduceOp.MAX)
 info=dict(ts=time.time(),loss=float(total/n),n=int(n),grad=float(norm),peak=torch.cuda.max_memory_allocated(),duration=float(dt),method=method,implementation='answer_fast',strict=True)
 return info,[total,n,norm]+grads+[t.detach().clone() for w in p for t in (w,w.grad,opt.state[w]['exp_avg'],opt.state[w]['exp_avg_sq'],opt.state[w]['step'])]
def compare(ref,got):
 return agree(all(torch.equal(a,b) and torch.isfinite(b).all() for a,b in zip(ref,got,strict=True)))
log('loaded',start,sha(out/'latest.pt'))
probe=rows(start+1)[:3]
gold=run(restore(state),probe,0)[1]
choices=[]
for m in [64,-64,32,16]:
 info,outcome=run(restore(state),probe,m)
 ok=compare(gold,outcome)
 log('pilot',m,ok,info['duration'])
 if ok:choices.append((info['duration'],m))
assert choices
ref=restore(state)
truth=[]
for i in (1,2):
 truth.append(run(ref,rows(start+i),0))
 log('reference',i,truth[-1][0])
torch.use_deterministic_algorithms(False)
old_info,old_state=run(restore(state),rows(start+1),0)
torch.use_deterministic_algorithms(True)
log('legacy_equal',compare(truth[0][1],old_state),old_info)
for _,method in sorted(choices):
 arm=restore(state)
 times=[]
 for i in (1,2):
  info,got=run(arm,rows(start+i),method)
  ok=compare(truth[i-1][1],got)
  log('gate',method,i,ok,info)
  if not ok:break
  times.append(info['duration'])
  if i==1:
   f=P(f'fast29/replay-{rank}.pt')
   write(snapshot(arm,start+i),f)
   arm=restore(torch.load(f,map_location='cpu',weights_only=True))
 if len(times)==2 and sum(times)<min(2*float(os.environ['BASELINE_SEC']),sum(x[0]['duration'] for x in truth)):break
else:raise RuntimeError('no exact speedup')
log('PASS',method,times)
arm=restore(state)
for number in range(start+1,cfg['steps']+1):
 info,got=run(arm,rows(number),method)
 if number<=start+2:
  assert compare(truth[number-start-1][1],got)
  log('LIVE_REPLAY_OK',number)
 info.update(step=number)
 if should_validate(number,cfg):
  info['val'],info['val_n']=run(arm,[row(i,True) for i in range(lane,256,4)],0,False)
  if lane==0:
   s=snapshot(arm,number)
   if number in BRIDGE_STEPS:write({k:v for k,v in s.items() if k!='optimizer'},out/f'bridge-{number}.pt')
   write(s,out/'latest.pt')
  dist.barrier()
  if lane==0:
   with (out/'fast29-checkpoints.jsonl').open('a') as fp:
    print(json.dumps(dict(step=number,sha=sha(out/'latest.pt'),code=sha(__file__))),file=fp)
 if lane==0:
  with (out/'log').open('a') as fp:print(json.dumps(info),file=fp)
dist.destroy_process_group()
