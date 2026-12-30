from models import *
from arch_helpers import layers
from plans import unpack_row
import numpy as np,torch.distributed as dist,time
from torch.nn import functional as F
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
dev=torch.device('cuda',rank)
dist.init_process_group('gloo',timeout=__import__('datetime').timedelta(seconds=180))
assert dist.get_world_size()==4
torch.manual_seed(811)
def log(**kw):
 if rank==0:print(json.dumps(dict(time=time.time(),**kw)),flush=True)
D,_=load('Q',dev);truncate(D,18);B,head=load('S',dev)
buf={}
def capture(m,args,kw):buf['h']=args[0].detach()
B.layers[20].register_forward_pre_hook(capture,with_kwargs=True)
@torch.no_grad()
def prepare(i):
 ids,p=unpack_row(ROOT/'plans/QS'/('%05d.bin'%(i//32)),i%32)
 t=torch.tensor([ids.tolist()],device=dev)
 y=B(input_ids=t,use_cache=False).last_hidden_state
 x=aligned(D,[p],'Q')[0]
 pairs=[int(j) for _,j in p.pairs if int(j)<len(ids)-1]
 pos=torch.tensor([pairs[j] for j in np.linspace(0,len(pairs)-1,16,dtype=int)],device=dev)
 return x.float(),pos,head(y[:,pos]).float().log_softmax(-1)
tag='18skip'
source=ROOT/'sweep'/tag/'0.pt'
c=torch.load(source,map_location=dev,weights_only=True)
assert c['config']['cuts']==[17,19] and c['step']==0
w=torch.nn.Parameter(c['bridge']['linear.weight']);b=torch.nn.Parameter(c['bridge']['linear.bias'])
cfg=dict(init=sha(source),plan=sha(ROOT/'plans/QS/manifest.json'),seed=811)
opt=torch.optim.AdamW([dict(params=[w],weight_decay=.01),dict(params=[b],weight_decay=0.)],lr=1.e-4,fused=True)
start=0;state=ROOT/'latest.pt'
if state.exists():
 ck=torch.load(state,map_location=dev,weights_only=True);assert ck['config']==cfg
 with torch.no_grad():w.copy_(ck['w']);b.copy_(ck['b'])
 opt.load_state_dict(ck['opt']);start=ck['step']
assert [p['weight_decay'] for p in opt.param_groups]==[.01,0.]
log(config=cfg,start=start,wd=[.01,0.])
for step in range(start+1,5001):
 t0=time.time();opt.zero_grad()
 total=0.
 for j in [0,4]:
  ix=64+(step-1)*8+rank+j
  x,p,lp=prepare(ix if ix<4160 else ix+64)
  h=F.linear(x,w,b).bfloat16()[None]
  with layers(B,20,None):y=B(inputs_embeds=h,use_cache=False).last_hidden_state
  z=head(y[:,p]).float().log_softmax(-1)
  loss=(lp.exp()*(lp-z)).sum(-1).mean()/2
  loss.backward();total+=loss.detach()
 for par in (w,b):
  grad=par.grad.cpu();dist.all_reduce(grad);par.grad.copy_(grad.div_(4))
 norm=torch.nn.utils.clip_grad_norm_([w,b],1.,error_if_nonfinite=True)
 for g in opt.param_groups:g['lr']=1e-4*min(1.,step/64)
 opt.step()
 if step<=3 or step%8==0:
  val=total.cpu();dist.all_reduce(val);log(step=step,kl=float(val/4),sec=time.time()-t0)
 if not rank and (step%128==0 or step==5000):
  tmp=ROOT/'state.tmp';torch.save(dict(w=w.detach(),b=b.detach(),config=cfg,step=step,opt=opt.state_dict()),tmp);tmp.replace(state)
if not rank:
 f=ROOT/'QS.pt';torch.save(dict(step=5000,config=dict(cuts=[17,19],source=cfg),bridge={'linear.weight':w.detach().cpu(),'linear.bias':b.detach().cpu()}),f)
 (ROOT/'QS.sha').write_text(sha(f))
dist.barrier();dist.destroy_process_group()
