import os,json,torch,hashlib,sys
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoModelForImageTextToText,AutoTokenizer
from common_endpoints import Alignment
from arch_helpers import branch_forward
torch.manual_seed(1402)
A='models/Llama-3.2-3B';B='models/Qwen3.5-4B-Base'
kw=dict(dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
def stack(p):
 m=AutoModelForImageTextToText.from_pretrained(B,**kw) if p==B else AutoModelForCausalLM.from_pretrained(A,**kw)
 t=m.model.language_model if p==B else m.model
 t.layers=t.layers[:8 if p==B else 14];t.norm=torch.nn.Identity()
 t.config.num_hidden_layers=len(t.layers)
 return t.eval().requires_grad_(False).cuda()
def save(k,w,b):
 assert tuple(w.shape)==(2560,3072) and torch.isfinite(w).all() and torch.isfinite(b).all()
 with open(k+'.pt','xb') as f:torch.save({'bridge':{'linear.weight':w.float().cpu(),'linear.bias':b.float().cpu()},'config':{'cuts':(13,7)}},f)
@torch.no_grad()
def collect():
 assert hashlib.sha256(Path('train.jsonl').read_bytes()).hexdigest()=='9d7947caf214f5f74f0091881fa0fbb76a48baba36d9ed5068cfe8d6d3822549'
 a,b=map(AutoTokenizer.from_pretrained,[A,B]);al=Alignment(a,b)
 x,y=stack(A),stack(B)
 rows=[];seen=set()
 for idx,line in enumerate(open('train.jsonl')):
  ids=b.encode(json.loads(line)['text'].strip(),add_special_tokens=False)[:65]
  if len(ids)!=65 or tuple(ids) in seen or not all(i in al.bbytes for i in ids):continue
  seen.add(tuple(ids));rows.append([idx,ids])
  if len(rows)==2048:break
 assert len(rows)==2048,len(rows)
 Path('train_ids.json').write_text(json.dumps(rows))
 for j in range(0,len(rows),16):
  dest=Path('cachefit')/f'{j:04}.pt'
  if dest.exists():continue
  ids=torch.tensor([z[:-1] for i,z in rows[j:j+16]],device='cuda')
  plans=[al.plan(z) for z in ids.tolist()]
  u=branch_forward(x,plans)[torch.arange(16)[:,None],[p.at_b for p in plans]]
  v=y(ids,use_cache=False).last_hidden_state
  assert u.shape==(16,64,3072) and v.shape==(16,64,2560)
  torch.save((u.cpu(),v.cpu()),dest.with_suffix('.tmp'));dest.with_suffix('.tmp').rename(dest)
  print(j+16,flush=True)
def fit():
 files=sorted(Path('cachefit').glob('*.pt'));assert len(files)==128
 def get(f):return [z.cuda().flatten(0,1).float() for z in torch.load(f,weights_only=True)]
 sx,sy,xx,xy,yy=[torch.zeros(shape,device='cuda',dtype=torch.double) for shape in (3072,2560,(3072,3072),(3072,2560),())]
 n=0
 for f in files:
  x,y=get(f);n+=len(x);sx+=x.sum(0);sy+=y.sum(0);xx+=x.T@x;xy+=x.T@y;yy+=y.square().sum()
 mx,my=sx/n,sy/n;xx-=n*mx[:,None]*mx;xy-=n*mx[:,None]*my;yy-=n*my.square().sum()
 w=torch.linalg.solve(xx+1e-3*xx.diag().mean()*torch.eye(3072,device='cuda'),xy).T
 save('ridge',w,my-w@mx)
 u,s,v=torch.linalg.svd(xy,full_matrices=False)
 w=(u@v).T*(yy/xx.trace()).sqrt()
 save('proc',w,my-w@mx)
 m=torch.nn.Linear(3072,2560).cuda();save('random',m.weight,m.bias)
 opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=0.)
 for i in range(2000):
  if i%128==0:order=torch.randperm(128).tolist()
  x,y=get(files[order[i%128]])
  opt.zero_grad();loss=(m(x)-y).square().mean();loss.backward();opt.step()
  if i%100==0:print(i,loss.item(),flush=True)
 save('mse',m.weight,m.bias)
if __name__=='__main__':{'collect':collect,'fit':fit}[sys.argv[1]]()
