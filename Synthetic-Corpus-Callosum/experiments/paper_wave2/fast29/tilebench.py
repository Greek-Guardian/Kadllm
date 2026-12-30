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
state=torch.load(f'fast29/s384/r{r}/latest.pt',map_location='cpu',weights_only=True)
cfg=state['config'];start=state['step']
assert cfg['uv_rank']==r and start==384 and cfg['chunk']==16 and cfg['batch']==256
assert cfg['parent']==sha('formal/g30-32-run/latest.pt')
with open('formal/g30-32.train') as f:
 lines=list(itertools.islice(f,start*256,(start+2)*256))
assert len(lines)==512
batches=[[json.loads(x) for x in lines[k+lane:k+256:4]] for k in (0,256)]
sig=hashlib.sha256(''.join(lines).encode()).hexdigest()
signs=[None]*8;dist.all_gather_object(signs,sig);assert len(set(signs))==1
dp=[dist.new_group(list(range(i,i+4))) for i in (0,4)][which]
pair=[dist.new_group([i,i+4]) for i in range(4)][lane]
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
p,_=restore(state)
rows=batches[0];n=count(rows)
x,y=frozen(rows[0]);idx=torch.tensor(rows[0]['valid'],device=dev)
z=student(lift(p,x)).detach()
def diagnostic():
 for w in p:w.grad=None
 q=student(lift(p,x));q.retain_grad()
 loss=chunked(head,q,y,idx,cap,16,n)
 return loss,q.grad,torch.cat([w.grad.flatten() for w in p])
orig=diagnostic();rep=diagnostic()
log('default-repeat',[rel(l,k) for l,k in zip(orig,rep)])
torch.use_deterministic_algorithms(True)
x,y=frozen(rows[0])
z=student(lift(p,x)).detach()
ref=diagnostic();rep=diagnostic()
log('strict-repeat',[rel(l,k) for l,k in zip(ref,rep)],'vs-default',[rel(l,k) for l,k in zip(orig,ref)])
assert allok(all(same(l,k) for l,k in zip(ref,rep)))
graph=HeadGraph(head,z,cap)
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
def testhead():
 choices=[]
 for method in ['16','graph','32','64','128','64back16','128back16','bmm64','bmm64back16','bmm128','hi64','hi128','hi64back16','hi128back16']:
  def fn():return candidate(method,z,y,idx,n)
  l,g=fn()
  t=now()
  for _ in range(3):l,g=fn()
  ms=(now()-t)*1000/3
  ok=allok(same(l,ref[0]) and same(g,ref[1]))
  with open(f'fast29/tile-diag-{rank}.jsonl','a') as fp:print(json.dumps([method,len(idx),ok,ms,rel(ref[1],g),float(l-ref[0])]),file=fp)
  log('head',method,ok,round(ms,2),rel(ref[1],g))
  timer=torch.tensor(ms,device=dev)
  dist.all_reduce(timer,op=dist.ReduceOp.MAX)
  if ok and method!='16':choices.append((float(timer),method))
 return sorted(choices)
choices=testhead()
log('eligible',choices)
def mbcheck():
 x1,y1=frozen(rows[1]);h=lift(p,x)
 h1=lift(p,x1)
 with torch.no_grad():
  y2=b(input_ids=torch.tensor([row['reader'] for row in rows[:2]],device=dev),use_cache=False).last_hidden_state
  z2=student(torch.cat([h,h1]))
  yerr=rel(y,y2[:1]);zerr=rel(z,z2[:1])
  log('mb2',yerr,zerr,'gate',allok(yerr[0] and zerr[0]))
mbcheck()
old_flag=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
with torch.no_grad():
 x0,y0=frozen(rows[0]);x1,y1=frozen(rows[1])
 hh=lift(p,x0);zz=student(hh)
 y2=b(input_ids=torch.tensor([row['reader'] for row in rows[:2]],device=dev),use_cache=False).last_hidden_state
 z2=student(torch.cat([hh,lift(p,x1)]))
 log('mb2-no-reduced',rel(y0,y2[:1]),rel(zz,z2[:1]),'vs-original',rel(z,zz))
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old_flag
del rep,orig,ref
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
 if len(rows)==64:timing.append(float(dt))
 log('step',len(rows),share,use_graph,float(dt),float(total/n),int(n),float(norm),round(torch.cuda.max_memory_allocated()/2**30,3))
 return [total.detach(),n,norm]+g+[t.detach().clone() for w in p for t in (w,w.grad,opt.state[w]['exp_avg'],opt.state[w]['exp_avg_sq'],opt.state[w]['step'])]
def diff(a,c):
 errors=[(i,rel(l,h)) for i,(l,h) in enumerate(zip(a,c,strict=True)) if not same(l,h)]
 ok=allok(not errors)
 log('compare',ok,errors[:4]);return ok
def resume(arm):
 p,o=arm
 f=P(f'fast29/tile-restart-{rank}.pt')
 torch.save(dict(bridge=dict(zip(('left','right','bias'),p)),optimizer=o.state_dict(),step=385,config=cfg),f)
 s=torch.load(f,map_location='cpu',weights_only=True)
 return restore(s)
pilot=rows[:4]
gold=step(restore(state),pilot)
assert diff(gold,step(restore(state),pilot,True))
graph_ok=False
for _,method in choices:
 if diff(gold,step(restore(state),pilot,True,method)):
  graph_ok=method
  break
timing=[]
refarm=restore(state);fastarm=restore(state)
torch.use_deterministic_algorithms(False)
legacyarm=restore(state)
legacy=step(legacyarm,batches[0])
torch.use_deterministic_algorithms(True)
for i,rows in enumerate(batches):
 gold=step(refarm,rows)
 if i==1:
  torch.use_deterministic_algorithms(False)
  legacy=step(legacyarm,rows)
  torch.use_deterministic_algorithms(True)
 legacy_ok=diff(gold,legacy)
 log('legacy-gate',legacy_ok)
 if i==0:allow=legacy_ok
 else:allow=allow and legacy_ok
 test=step(fastarm,rows,True,graph_ok)
 if not diff(gold,test):
  if graph_ok:
   graph_ok=False
   fastarm=restore(state) if i==0 else restore(torch.load(f'fast29/tile-restart-{rank}.pt',map_location='cpu',weights_only=True))
   assert diff(gold,step(fastarm,rows,True,False))
  else:raise RuntimeError('shared drift')
 if i==0:fastarm=resume(fastarm)
log('FULL_PASS',graph_ok,allow,timing)
if rank==0:
 P('fast29/tile-verdict.json').write_text(json.dumps(dict(code=sha('fast29/tilebench.py'),head=sha('fast29/tiles.py'),input=sig,method=graph_ok,legacy=allow,times=timing)))
dist.barrier()
dist.destroy_process_group()
