"""冻结两端，分布式训练仿射桥。单样本微批、精确全局有效位归一化。"""
from pathlib import Path
import argparse,json,os,contextlib,hashlib,math
import torch,torch.distributed as dist
from torch import nn
from objective import chunked,values
from data import batches

class Skip(nn.Module):
 def forward(self,hidden_states,*args,**kwargs):return hidden_states

@contextlib.contextmanager
def suffix(reader,j):
 first=reader.layers[:j]
 try:
  for i in range(j):reader.layers[i]=Skip()
  yield
 finally:
  for i,m in enumerate(first):reader.layers[i]=m

def load(path):
 from transformers import AutoModelForImageTextToText
 m=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
 b=m.model.language_model
 assert not getattr(b.config,'num_kv_shared_layers',0) and not getattr(b.config,'hidden_size_per_layer_input',0)
 return b,m.lm_head

def inputs(a,b,row,device):
 with torch.no_grad():
  x=a(input_ids=torch.tensor([row['donor']],device=a.device),use_cache=False).last_hidden_state[:,row['ends']].to(device)
  y=b(input_ids=torch.tensor([row['reader']],device=device),use_cache=False).last_hidden_state
 return x.float(),y

BRIDGE_STEPS=(128,512,2000,5000,10000)

def should_validate(step,cfg):
 # 保留常规验证节奏，额外覆盖未对齐到验证间隔的里程碑。
 return step==1 or step%cfg['interval']==0 or step==cfg['steps'] or step in BRIDGE_STEPS

def run():
 ap=argparse.ArgumentParser()
 for field in ('recipe','out'):ap.add_argument(field)
 ap.add_argument('--resume',action='store_true')
 args=ap.parse_args()
 cfg=json.load(open(args.recipe))
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
 device=torch.device('cuda',rank);dist.init_process_group('nccl');world=dist.get_world_size()
 assert cfg['batch']%world==0
 assert cfg['corpus_sha']==hashlib.sha256(Path('../formal/manifest.json').read_bytes()).hexdigest()
 out=Path(args.out);out.mkdir(exist_ok=True)
 state=out/'latest.pt'
 assert state.exists()==args.resume
 a,_=load(cfg['donor']);del _
 a.layers=a.layers[:cfg['i']];a.norm=nn.Identity();a.to(torch.device('cuda',rank+world))
 b,head=load(cfg['reader']);b.to(device);head.to(device)
 cap=getattr(b.config,'final_logit_softcapping',None)
 multiplier=getattr(b.config,'output_multiplier',None)
 assert ('Muse-Glimmer' in cfg['reader']) == (multiplier is not None)
 assert len(a.layers)==cfg['i'] and 0<cfg['j']<len(b.layers)
 torch.manual_seed(cfg['seed'])
 m=nn.Linear(a.config.hidden_size,b.config.hidden_size,device=device)
 nn.init.zeros_(m.bias)
 opt=torch.optim.AdamW([dict(params=[m.weight],weight_decay=.01),dict(params=[m.bias],weight_decay=0.)],lr=cfg['lr'])
 if rank==0:print(json.dumps(dict(event='ready',donor_layers=len(a.layers),reader_layers=len(b.layers),donor_dim=a.config.hidden_size,reader_dim=b.config.hidden_size,head_multiplier=multiplier,softcap=cap,wd=[g['weight_decay'] for g in opt.param_groups])),flush=True)
 start=0
 if args.resume:
  s=torch.load(state,map_location='cpu',weights_only=True);assert s['config']==cfg
  start=s['step'];m.load_state_dict(s['bridge']);opt.load_state_dict(s['optimizer'])
 assert [v['weight_decay'] for v in opt.param_groups]==[.01,0.]
 train=batches(cfg,'train',rank,world,start)
 def batch(rows,update):
  n=torch.tensor(sum(len(r['valid']) for r in rows),device=device)
  dist.all_reduce(n)
  total=torch.zeros((),device=device)
  for row in rows:
   x,y=inputs(a,b,row,device)
   idx=torch.tensor(row['valid'],device=device)
   with torch.set_grad_enabled(update),suffix(b,cfg['j']):
    z=b(inputs_embeds=m(x).to(y.dtype),use_cache=False).last_hidden_state
    if update:total+=chunked(head,z,y,idx,cap,cfg['chunk'],n,multiplier)
    else:
     for j in idx.split(cfg['chunk']):total+=values(head,z[0,j],y[0,j],cap,multiplier).sum()
  dist.all_reduce(total)
  assert torch.isfinite(total)
  return float(total/n),int(n)
 for step in range(start+1,cfg['steps']+1):
  opt.zero_grad(set_to_none=True)
  for g in opt.param_groups:g['lr']=cfg['lr']*min(1.,step/cfg['warmup'])
  loss,n=batch([next(train) for _ in range(cfg['batch']//world)],True)
  for p in m.parameters():dist.all_reduce(p.grad)
  norm=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
  opt.step()
  r=dict(step=step,loss=loss,n=n,grad=float(norm),peak=torch.cuda.max_memory_allocated())
  if should_validate(step,cfg):
   val=batches(cfg,'val',rank,world,0)
   r['val'],r['val_n']=batch([next(val) for _ in range(cfg['eval_batch']//world)],False)
   if rank==0:
    torch.save(dict(config=cfg,step=step,optimizer=opt.state_dict(),bridge=m.state_dict()),out/'tmp.pt')
    if step in BRIDGE_STEPS:
     torch.save(dict(config=cfg,step=step,bridge=m.state_dict()),out/'bridge.tmp')
     (out/'bridge.tmp').replace(out/f'bridge-{step}.pt')
    # 先提交里程碑桥，再提交恢复状态，避免断点跳过未写完的桥。
    (out/'tmp.pt').replace(state)
  if rank==0:print(json.dumps(r),flush=True)
 dist.destroy_process_group()
if __name__=='__main__':run()
