import sys,os,time,json,hashlib
from contextlib import nullcontext
from pathlib import Path as P
import numpy as np,torch,torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM
import recipe as R,ops
F=torch.nn.functional
rank=int(os.environ['LOCAL_RANK'])
assert int(os.environ['WORLD_SIZE'])==8
torch.cuda.set_device(rank)
torch.set_num_threads(2)
torch.manual_seed(811)
torch.set_float32_matmul_precision('high')
dev=torch.device('cuda',rank)
dist.init_process_group('nccl',device_id=dev)
def log(*a):
 if not rank:print(time.strftime('%F %T'),*a,flush=True)
def load(k):
 model=AutoModelForCausalLM.from_pretrained(f'Qwen3-{k}B-Base',dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
 if k==8:
  model.model.layers=model.model.layers[:4]
  model.lm_head=torch.nn.Identity()
 assert not any(p.requires_grad for p in model.parameters())
 return model.to(dev)
a=load(8);b=load(4)
log('frozen',torch.cuda.memory_allocated())
base=P('heavy-relay-linear-10000')
cfg=json.load((base/'config.json').open())
assert cfg['steps']==10000 and cfg['global_batch']==256 and cfg['microbatch']==8
pool=R.Corpus(P('heavy-relay-corpus'))
val=R.raw('val')
teachers={s:np.load(base/f'teacher-{s}.npy',mmap_mode='r') for s in R.SOURCES}
def read(f):return torch.load(f,map_location='cpu',weights_only=True)
class UV(torch.nn.Module):
 def __init__(self,k):
  super().__init__()
  for name,t in read(f'init{k}.pt').items():setattr(self,name,torch.nn.Parameter(t))
 def forward(self,h):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   return F.linear(F.linear(h.float(),self.V),self.U,self.bias)
def student(h):
 for start in range(4,36,4):
  def segment(x,i=start):return ops.blocks(b,x,i,i+4)[0]
  h=checkpoint(segment,h,use_reentrant=False,preserve_rng_state=False)
 return ops.logits(b,h[:,-16:])
def verify(opt):
 assert [g['weight_decay'] for g in opt.param_groups]==[.01,0.]
def state_equal(x,y):
 if torch.is_tensor(x):return torch.equal(x,y)
 if isinstance(x,dict):return x.keys()==y.keys() and all(state_equal(x[k],y[k]) for k in x)
 if isinstance(x,list):return len(x)==len(y) and all(state_equal(i,j) for i,j in zip(x,y))
 return x==y
def train(k):
 out=P(f'r{k}');out.mkdir(exist_ok=True)
 c=dict(cfg,init='best5824_svd_sqrt',width=k,manifest=hashlib.sha256(P('manifest').read_bytes()).hexdigest())
 save=out/'latest.pt'
 def setup():
  model=UV(k).to(dev)
  opt=torch.optim.AdamW([dict(params=[model.U,model.V],weight_decay=.01),dict(params=[model.bias],weight_decay=0.)],lr=R.PEAK,fused=True)
  step,best=0,float('inf')
  if save.exists():
   z=read(save);assert z['config']==c
   model.load_state_dict(z['bridge']);opt.load_state_dict(z['optim'])
   step,best=z['step'],z['best']
   assert all(t['step'].item()==step for t in opt.state.values())
  verify(opt)
  return model,opt,step,best
 model,opt,step,best=setup()
 ddp=DDP(model,device_ids=[rank],broadcast_buffers=False)
 log('start',k,step,c)
 start=time.monotonic()
 for i in range(step,10000):
  idx=pool.indices(i,rank,256)
  lr=R.lr_at(i,10000)
  for g in opt.param_groups:g['lr']=lr
  opt.zero_grad(set_to_none=True)
  running=0.
  for j,ids in enumerate(pool.batch(idx,dev).split(8)):
   with ddp.no_sync() if j<3 else nullcontext():
    with torch.no_grad():
     x=ops.lower(a,ids,3)
     y=np.stack([teachers[s][q] for s,q in idx[j*8:j*8+8]])
     target=b.lm_head(torch.from_numpy(y).to(dev).view(torch.bfloat16)).float()
    mapped=ddp(x)
    z=student(mapped)
    if i==0 and j==0:
     with torch.no_grad():
      assert torch.equal(z,ops.split_logits(b,mapped,3,16))
      log('checkpoint forward identical',x.shape,z.shape)
    loss=ops.kl(z,target)/4
    loss.backward()
    running+=loss.detach()
  norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
  if i==1:
   other,optim,cur,_=setup()
   assert cur==1 and idx==R.Corpus(P('heavy-relay-corpus')).indices(cur,rank,256)
   assert state_equal(model.state_dict(),other.state_dict())
   for g in optim.param_groups:g['lr']=R.lr_at(cur,10000)
   assert state_equal(opt.state_dict(),optim.state_dict())
   for p,q in zip(model.parameters(),other.parameters()):q.grad=p.grad.clone()
   optim.step()
  opt.step()
  if i==1:
   assert state_equal(model.state_dict(),other.state_dict()) and state_equal(opt.state_dict(),optim.state_dict())
   dist.barrier();log('restart optimizer and next sample identical',k)
   del other,optim
  n=i+1
  if n<=8 or n%16==0:
   stats=torch.stack((running,norm.float()))
   dist.all_reduce(stats,op=dist.ReduceOp.AVG)
   assert torch.isfinite(stats).all()
   log('train',k,n,lr,stats.tolist(),time.monotonic()-start,torch.cuda.max_memory_allocated())
  if n in (1,16,32) or n%64==0 or n==10000:
   scores=R.validation(a,b,model,rank,dev,val)
   avg=sum(scores.values())/len(scores)
   assert np.isfinite(avg)
   log('val',k,n,avg,scores)
   if avg<best:
    best=avg
    if not rank:R.atomic_save(dict(bridge=model.state_dict(),step=n,mean=best,config=c),out/'best.pt')
  if n in (1,16,32) or n%128==0 or n==10000:
   if not rank:R.atomic_save(dict(bridge=model.state_dict(),optim=opt.state_dict(),step=n,best=best,config=c),save)
   dist.barrier()
 if not rank:
  assert read(save)['step']==10000 and read(out/'best.pt')['mean']==best
  (out/'done').write_text(str(best))
 dist.barrier()
def pilot():
 # 单独的试跑，不写入正式断点。以同一真实微批验证更新后的下一步。
 def init():
  m=UV(64).to(dev)
  o=torch.optim.AdamW([dict(params=[m.U,m.V],weight_decay=.01),dict(params=[m.bias],weight_decay=0.)],lr=R.lr_at(0,10000),fused=True)
  return m,o
 m,o=init()
 for i in [0,1]:
  idx=pool.indices(i,rank,256)[:8]
  ids=pool.batch(idx,dev)
  with torch.no_grad():
   h=ops.lower(a,ids,3)
   y=np.stack([teachers[s][q] for s,q in idx])
   target=b.lm_head(torch.from_numpy(y).to(dev).view(torch.bfloat16)).float()
  o.zero_grad(set_to_none=True)
  for g in o.param_groups:g['lr']=R.lr_at(i,10000)
  z=student(m(h))
  with torch.no_grad():assert torch.equal(z,ops.split_logits(b,m(h),3,16))
  loss=ops.kl(z,target)
  loss.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
  if i:
   x=read(f'pilot{rank}.pt')
   assert x['next']==i and idx==R.Corpus(P('heavy-relay-corpus')).indices(x['next'],rank,256)[:8]
   other,opt=init()
   other.load_state_dict(x['m']);opt.load_state_dict(x['o'])
   verify(opt)
   for g in opt.param_groups:g['lr']=R.lr_at(i,10000)
   assert state_equal(m.state_dict(),other.state_dict()) and state_equal(o.state_dict(),opt.state_dict())
   with torch.no_grad():assert torch.equal(z,ops.split_logits(b,other(h),3,16))
   for p,q in zip(m.parameters(),other.parameters()):q.grad=p.grad.clone()
   opt.step()
  o.step()
  if not i:torch.save(dict(m=m.state_dict(),o=o.state_dict(),next=1),f'pilot{rank}.pt')
  else:
   assert state_equal(m.state_dict(),other.state_dict()) and state_equal(o.state_dict(),opt.state_dict())
  log('independent pilot',i,float(loss.detach()),torch.cuda.max_memory_allocated())
 dist.barrier()
 log('next-step checkpoint replay passed with identical gradient')
pilot()
for k in map(int,sys.argv[1:]):train(k)
dist.destroy_process_group()
