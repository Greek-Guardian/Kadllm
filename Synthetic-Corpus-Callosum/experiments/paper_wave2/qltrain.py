from settings import *
from models import load,aligned,truncate
from plans import unpack_row
from arch_helpers import layers
import torch,numpy as np,time,sys
from torch.nn import functional as F
tag=sys.argv[1];depth=int(tag[:2]);dev='cuda'
dest=ROOT/'sweep'/tag;dest.mkdir(parents=True,exist_ok=True)
torch.manual_seed(811)
def log(**kw):
 print(json.dumps(dict(t=time.time(),**kw)),flush=True)
D,_=load('Q',dev);B,head=load('L',dev)
typ=D.config.layer_types[depth-1];truncate(D,depth)
buf={}
def grab(m,args,kwargs):buf['h']=args[0].detach()
B.layers[18].register_forward_pre_hook(grab,with_kwargs=True)
@torch.no_grad()
def prepare(i):
 ids,p=unpack_row(ROOT/'plans/QL'/('%05d.bin'%(i//32)),i%32)
 t=torch.as_tensor(ids,dtype=torch.long,device=dev)[None]
 y=B(input_ids=t,use_cache=False).last_hidden_state;h=buf['h']
 x=aligned(D,[p],'Q')[0].unsqueeze(0)
 pairs=[int(j) for _,j in p.pairs if int(j)<len(ids)-1]
 pos=torch.tensor([pairs[j] for j in np.linspace(0,len(pairs)-1,16,dtype=int)],device=dev)
 return x,h,pos,head(y[:,pos]).float(),int(pos[0]),len(ids),len(pairs)
def suffix(h,pos):
 with layers(B,18,None):y=B(inputs_embeds=h,use_cache=False).last_hidden_state
 return head(y[:,pos]).float()
def report(step):
 w=link.weight.detach().double();b=link.bias.detach().double()
 v=torch.ones(w.shape[1],device=dev,dtype=w.dtype)
 for _ in range(50):
  v=w.T@(w@v);v/=v.norm()
 s=(w@v).norm();u=w@v/s
 log(step=step,sigma=s.item(),energy=(s*s/w.square().sum()).item(),bias=b.norm().item(),cos=abs(float(u@b/b.norm())))
 config=dict(cuts=[depth-1,17],tag=tag,kind=typ,wd=[.01,0],seed=811,batch=8,source=sha(ROOT/'plans/QL/manifest.json'))
 tmp=dest/'new.tmp';torch.save(dict(step=step,config=config,bridge={'linear.weight':w.float().cpu(),'linear.bias':b.float().cpu()}),tmp);tmp.replace(dest/f'{step}.pt')
link=torch.nn.Linear(2560,3072,device=dev)
opt=torch.optim.AdamW([dict(params=[link.weight],weight_decay=.01),dict(params=[link.bias],weight_decay=0.)],lr=1e-4,fused=True)
log(phase='loaded',typ=typ,wd=[g['weight_decay'] for g in opt.param_groups])
xs=[];ys=[];ps=[];counts=[]
for k in range(64):
 i=(k%8)*8+k//8
 x,y,pos,_,j,n,m=prepare(i)
 xs.append(x[0,pos].float());ys.append(y[0,pos].float());ps.append(pos);counts.append((n,m))
 if k==0:log(phase='first',n=n,paired=m)
X=torch.cat(xs);Y=torch.cat(ys);P=torch.cat(ps)
torch.save(dict(x=X.cpu(),y=Y.cpu(),pos=P.cpu(),counts=counts),dest/'init.pt')
for ix in [P==0,P>0]:
 if ix.any():log(n=int(ix.sum()),xnorm=float(X[ix].norm(dim=1).median()),ynorm=float(Y[ix].norm(dim=1).median()),ymax=float(Y[ix].norm(dim=1).max()))
with torch.no_grad():
 keep=P>0 if 'skip' in tag else P>=0
 x=X[keep];y=Y[keep]
 if 'clip' in tag:y=y*(y.norm(dim=1).median()/y.norm(dim=1,keepdim=True).clamp_min(1e-6)).clamp_max(1.)
 xm=x.mean(0);ym=y.mean(0);x=x-xm;y=y-ym
 K=x@x.T;K.diagonal().add_(K.diagonal().mean()*.01)
 W=torch.linalg.solve(K,y).T@x;bias=ym-W@xm
 link.weight.copy_(W);link.bias.copy_(bias)
report(0)
for step in range(1,513):
 t0=time.time();opt.zero_grad();losses=[]
 for j in range(8):
  x,_,p,t,*_=prepare(64+(step-1)*8+j)
  out=suffix(link(x.float()).bfloat16(),p)
  lp=t.log_softmax(-1);loss=(lp.exp()*(lp-out.log_softmax(-1))).sum(-1).mean()
  (loss/8).backward();losses.append(loss.detach())
 norm=torch.nn.utils.clip_grad_norm_(link.parameters(),1.,error_if_nonfinite=True)
 for g in opt.param_groups:g['lr']=1e-4*min(step/64,1.)
 opt.step()
 log(train=step,kl=float(torch.stack(losses).mean()),grad=float(norm),seconds=time.time()-t0)
 if step in (32,64,128,256,512):report(step)
