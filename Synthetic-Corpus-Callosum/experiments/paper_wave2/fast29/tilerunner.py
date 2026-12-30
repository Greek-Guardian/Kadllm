import os,time,json,itertools,hashlib,copy,traceback
from pathlib import Path as P
import torch,torch.distributed as dist
from train import load,inputs,suffix
from objective import chunked
from tiles import HeadGraph,grouped,strided
from torch import nn
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
dev=torch.device('cuda',rank)
dist.init_process_group('nccl',device_id=dev)
assert dist.get_world_size()==8
lane=rank%4;which=rank//4;r=(64,256)[which]
def log(*args):
 if lane==0:print(' '.join(map(str,(time.strftime('%T'),r,*args))),flush=True)
def now():
 torch.cuda.synchronize();return time.monotonic()
def same(x,y):
 return torch.equal(x,y) and torch.isfinite(x).all().item()
def rel(a,b):
 return [same(a,b),float((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-30))]
def allok(ok):
 v=torch.tensor(int(ok),device=dev);dist.all_reduce(v,op=dist.ReduceOp.MIN);return bool(v)
def sha(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
assert sha('train.py')=='30928fed04e74a48681986bad8eed62fc0bd87adb7af9ebff5a149d333ad85e9'
assert sha('objective.py')=='beec16de4f6aca24f44689f2676e49d39d2367730d139288cf221a35a92d4cde'

from objective import values
out=P(f'uv30run/r{r}')
mode=json.loads(P('fast29/approved.json').read_text())
assert sha('fast29/tilebench.py')==mode['code'] and sha('fast29/tiles.py')==mode['head']
state=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
cfg=state['config'];start=state['step']
assert cfg==json.loads((out/'cfg.json').read_text()) and cfg['uv_rank']==r
assert cfg['chunk']==16 and cfg['batch']==256 and start>=384
assert cfg['parent']==sha('formal/g30-32-run/latest.pt')
def train_stream():
 while True:
  with open('formal/g30-32.train') as f:
   count_rows=0
   for line in f:
    count_rows+=1;yield line
   assert count_rows and count_rows%4==0
train=train_stream()
for _ in range(start*256):next(train)
with open('formal/g30-32.val') as f:
 val=list(map(json.loads,itertools.islice(f,lane,256,4)))
assert len(val)==64
sig=mode['input']
dp=[dist.new_group(list(range(i,i+4))) for i in (0,4)][which]
pair=[dist.new_group([i,i+4]) for i in range(4)][lane]
marks=[None]*8;dist.all_gather_object(marks,start);assert len(set(marks))==1
torch.use_deterministic_algorithms(True)
log('start',sig,torch.__version__,torch.cuda.get_device_name())
a,_=load(cfg['donor']);del _
a.layers=a.layers[:cfg['i']];a.norm=nn.Identity();a.to(dev)
b,head=load(cfg['reader']);b.to(dev);head.to(dev)
cap=getattr(b.config,'final_logit_softcapping',None)
assert not cap and head.bias is None
log('loaded',now(),torch.cuda.memory_allocated()/2**30)
def restore(s):
 p=[nn.Parameter(s['bridge'][k].to(dev)) for k in ['left','right','bias']]
 opt=torch.optim.AdamW([dict(params=p[:2]),dict(params=p[2:])])
 opt.load_state_dict(copy.deepcopy(s['optimizer']))
 assert [g['weight_decay'] for g in opt.param_groups]==[.01,0.]
 assert all(int(v['step'])==s['step'] for v in opt.state.values())
 return p,opt
def lift(p,x):
 u,v,bias=p
 return ((x@v.T)@u.T+bias).bfloat16()
def student(h):
 with suffix(b,32):return b(inputs_embeds=h,use_cache=False).last_hidden_state
def frozen(row):return inputs(a,b,row,dev)
def count(rows):
 n=torch.tensor(sum(len(row['valid']) for row in rows),device=dev)
 dist.all_reduce(n,group=dp);return n
def frozen_pairs(rows):
 for i in range(0,len(rows),2):
  x,y=frozen(rows[i+which])
  def share(v):
   z=torch.empty((2,*v.shape[1:]),device=dev,dtype=v.dtype)
   dist.all_gather_into_tensor(z,v.contiguous(),group=pair)
   return z.split(1)
  xs=share(x.bfloat16());ys=share(y)
  for x,y in zip(xs,ys):yield x.float(),y
def candidate(method,z,y,idx,n):
 if method=='graph':return graph.compute(z,y,idx,n)
 if method.startswith('hi'):
  flag=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
  try:
   torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
   return grouped(head,z,y,idx,n,int(method[2:].split('back')[0]),'back' in method)
  finally:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flag
 op=strided if method.startswith('bmm') else grouped
 return op(head,z,y,idx,n,int(method.replace('bmm','').split('back')[0]),'back' in method)
def step(pair_opt,rows,share=False,use_graph=False):
 p,opt=pair_opt
 dist.barrier();torch.cuda.reset_peak_memory_stats()
 t=now()
 opt.zero_grad(set_to_none=True)
 for group in opt.param_groups:group['lr']=cfg['lr']
 n=count(rows);total=torch.zeros((),device=dev)
 source=frozen_pairs(rows) if share else map(frozen,rows)
 for i,(row,(x,y)) in enumerate(zip(rows,source,strict=True)):
  idx=torch.tensor(row['valid'],device=dev)
  z=student(lift(p,x))
  if use_graph:
   loss,g=candidate(use_graph,z,y,idx,n);z.backward(g)
   total+=loss
  else:total+=chunked(head,z,y,idx,cap,16,n)
 dist.all_reduce(total,group=dp)
 for w in p:dist.all_reduce(w.grad,group=dp)
 g=[w.grad.clone() for w in p]
 norm=nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True)
 opt.step()
 dur=now()-t
 dt=torch.tensor(dur,device=dev);dist.all_reduce(dt,op=dist.ReduceOp.MAX)

 return dict(ts=time.time(),loss=float(total/n),n=int(n),grad=float(norm),peak=torch.cuda.max_memory_allocated(),duration=float(dt))

arm=restore(state)
log('resume',start,[g['weight_decay'] for g in arm[1].param_groups],mode)
if mode['method']=='graph':
 graph=HeadGraph(head,torch.empty((1,512,head.weight.shape[1]),device=dev,dtype=torch.bfloat16),cap)
@torch.no_grad()
def validate(p):
 n=count(val);total=torch.zeros((),device=dev)
 for row in val:
  x,y=frozen(row)
  z=student(lift(p,x))
  for j in torch.tensor(row['valid'],device=dev).split(16):total+=values(head,z[0,j],y[0,j],cap).sum()
 dist.all_reduce(total,group=dp);assert torch.isfinite(total)
 return float(total/n),int(n)
for number in range(start+1,cfg['steps']+1):
 lines=list(itertools.islice(train,256))
 assert len(lines)==256
 if number==385:
  check=hashlib.sha256((''.join(lines)+''.join(itertools.islice(train,256))).encode()).hexdigest()
  assert check==sig
  train.close();train=train_stream()
  for _ in range(number*256):next(train)
 hashes=[None]*8;dist.all_gather_object(hashes,hashlib.sha256(''.join(lines).encode()).digest());assert len(set(hashes))==1
 rows=list(map(json.loads,lines[lane::4]))
 info=step(arm,rows,True,mode['method']);info['step']=number
 if number==385:
  saved=torch.load("fast29/"+mode['prefix']+f"restart-{rank}.pt",map_location='cpu',weights_only=True)
  assert saved['step']==385
  match=all(torch.equal(t.cpu(),saved['bridge'][key]) for t,key in zip(arm[0],('left','right','bias')))
  check=arm[1].state_dict()
  for i in range(3):
   for k in ('exp_avg','exp_avg_sq','step'):
    match=match and torch.equal(check['state'][i][k].cpu(),saved['optimizer']['state'][i][k])
  assert allok(match),'restart does not match accepted benchmark'
  log('LIVE_REPLAY_OK',number)
 info.update(implementation='fast29',method=mode['method'],strict=True,origin_step=384)
 if number%64==0 or number==cfg['steps']:
  info['val'],info['val_n']=validate(arm[0])
  if lane==0:
   data=dict(config=cfg,step=number,optimizer=arm[1].state_dict(),bridge=dict(zip(('left','right','bias'),[w.detach() for w in arm[0]])))
   torch.save(data,out/'pending.pt')
  dist.barrier()
  if lane==0:(out/'pending.pt').replace(out/'latest.pt')
  dist.barrier()
  if lane==0:
   with (out/'fast29-checkpoints.jsonl').open('a') as fp:
    print(json.dumps(dict(step=number,sha=sha(out/'latest.pt'),recipe=sha('fast29/approved.json'))),file=fp)
 if lane==0:
  with (out/'log').open('a') as fp:print(json.dumps(info),file=fp)
dist.destroy_process_group()
