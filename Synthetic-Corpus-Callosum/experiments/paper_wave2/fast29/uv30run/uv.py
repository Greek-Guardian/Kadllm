"""冻结端点，按父桥原始数据顺序与预算重新优化两个因子和偏置。"""
from pathlib import Path as P
import hashlib,json,sys,time,torch,numpy as np
from torch import nn
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
kind,r,op=sys.argv[1:]
r=int(r)
q=kind=='answer'
assert kind in ('answer','gem') and r in (64,256)
root=P('uv30run')
out=root/f'r{r}'
parent='p26answer/answer/bridge-11000.pt' if q else 'formal/g30-32-run/latest.pt'
h='b8aea419140fdc4e1027ed017da693a69a56dc10db030ab3589dec73caf8c027' if q else '0307244421095e24ddc0c0feb910f4a52450cad8783b74cc77136fb8e2c70a04'
assert sha('train.py')==('4577dca958022c42bf549db9d1f56cc087e60dc5f4add2b0839e8e1d68d1c62d' if q else '30928fed04e74a48681986bad8eed62fc0bd87adb7af9ebff5a149d333ad85e9')
assert sha('objective.py')=='beec16de4f6aca24f44689f2676e49d39d2367730d139288cf221a35a92d4cde'
assert sha(parent)==h
state=torch.load(parent,map_location='cpu',weights_only=True)
cfg=state['config']
assert state['step']==cfg['steps']==(11000 if q else 10000)
cfg.update(uv_rank=r,parent=h,uv_code=sha(__file__))
if op=='init':
 out.mkdir(parents=True,exist_ok=True)
 assert not (out/'latest.pt').exists()
 w=state['bridge']['weight'].double()
 u,s,v=torch.linalg.svd(w,full_matrices=False)
 t=s[:r].sqrt()
 left=(u[:,:r]*t).float().contiguous()
 right=(v[:r]*t[:,None]).float().contiguous()
 assert torch.allclose((w-left.double()@right.double()).norm(),s[r:].norm(),rtol=1e-6)
 torch.save(dict(left=left,right=right,bias=state['bridge']['bias']),out/'seed.pt')
 (out/'cfg.json').write_text(json.dumps(dict(cfg,init=sha(out/'seed.pt'))))
 print('init',r,w.shape,h,sha(out/'seed.pt'),flush=True)
 sys.exit()
cfg['init']=sha(out/'seed.pt')
assert json.loads((out/'cfg.json').read_text())==cfg
if op=='verify':
 z=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
 assert z['step']==cfg['steps'] and z['config']==cfg
 assert [g['weight_decay'] for g in z['optimizer']['param_groups']]==[.01,0.]
 assert len(z['optimizer']['state'])==3 and all(int(t['step'])==z['step'] for t in z['optimizer']['state'].values())
 assert all(torch.isfinite(x).all() for x in z['bridge'].values())
 (out/'done').write_text(sha(out/'latest.pt'))
 sys.exit()
class UV(nn.Module):
 def __init__(self,a,b,device):
  super().__init__()
  for k,x in torch.load(out/'seed.pt',map_location='cpu',weights_only=True).items():setattr(self,k,nn.Parameter(x.to(device)))
  assert self.left.shape==(b,r) and self.right.shape==(r,a)
 def forward(self,x):return (x@self.right.T)@self.left.T+self.bias
src=P('train.py').read_text()
def rep(a,b):
 global src
 assert src.count(a)==1,a
 src=src.replace(a,b)
rep('m=nn.Linear','m=UV')
rep('nn.init.zeros_(m.bias)','dist.barrier()')
rep('params=[m.weight]','params=[m.left,m.right]')
rep('r=dict(step=step','r=dict(ts=time.time(),step=step')
rep(' def source(name):',""" if start:assert len(opt.state)==3 and all(int(t['step'])==start for t in opt.state.values())
 if rank==0:print('UV',cfg,start,[g['weight_decay'] for g in opt.param_groups],flush=True)
 def source(name):""")
tr,va='formal/g30-32.train','formal/g30-32.val'
if q:
 tr,va='train.bin','val.bin'
 d=P('p26answer')
 info=json.loads((d/'data.json').read_text())
 assert cfg['data_sha']==sha(d/'data.json') and info['mask']==sha(d/'mask.npy') and info['prefixes']==sha(d/'prefixes.jsonl')
 mask=np.load(d/'mask.npy').ravel()
 idx=np.cumsum(mask)-1
 pref=[json.loads(l) for l in open(d/'prefixes.jsonl')]
 assert len(pref)==mask.sum()==25600 and len(mask)==256000
 rep('data=data[start*cfg[\'batch\']:]','data=data[min(start,10000)*256:]')
 rep('for row in data[rank::world]:',"""for slot in range(rank,len(data)+(256000-max(0,start-10000)*256 if name==args.train else 0),world):
   pos=slot-len(data)+max(0,start-10000)*256
   row=data[slot] if slot<len(data) else np.memmap(name,dtype='<u4',mode='r').reshape(-1,512)[pos]""")
 rep('   assert valid',"""   if slot>=len(data) and mask[pos]:
    sample=pref[idx[pos]]
    ids=sample['ids']
    cut=sample['boundary']
    assert ids[cut-3:cut+1]==[248068,271,248069,271] and len(ids)>cut+1
    valid=list(range(len(ids)))
   assert valid""")
 rep('ends=list(range(512))','ends=list(range(len(ids)))')
sys.argv=['train.py',str(out/'cfg.json'),tr,va,str(out)]+(['--resume'] if (out/'latest.pt').exists() else [])
exec(compile(src,'train.py','exec'),dict(__name__='__main__',UV=UV,time=time,**({k:globals()[k] for k in ('mask','pref','idx')} if q else {})))
