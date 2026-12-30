import torch,random,json,sys,hashlib
from pathlib import Path
from transformers import AutoTokenizer,AutoModelForCausalLM
from torch.nn import functional as F
r=int(sys.argv[1])
root=Path('wave2')/str(r)
root.mkdir(exist_ok=True)
f=Path('formal/grpo/step-0512.pt')
sha=hashlib.sha256(f.read_bytes()).hexdigest()
assert sha=='7843ddf10e5b47c4521ba75856a9fed49bbfd9273ec6277c101f91d7a9bace42'
c=torch.load(f,map_location='cpu',weights_only=True)
assert c['parent_step']==5824 and c['step']==512
W,b=[c['bridge']['linear.'+k].float().cuda() for k in ['weight','bias']]
u,s,v=torch.linalg.svd(W.double(),full_matrices=False)
T=((u[:,:r]*s[:r])@v[:r]).float()
del u,s,v
a='Qwen3-8B-Base'
z='Qwen3-4B-Base'
tok=AutoTokenizer.from_pretrained(a)
assert tok.get_vocab()==AutoTokenizer.from_pretrained(z).get_vocab()
data=Path('template19/train.jsonl')
rows=list(map(json.loads,data.open()))
random.Random(1402).shuffle(rows)
texts=[]
for row in rows:
 ids=tok.encode(row['prompt'],add_special_tokens=False)
 if len(ids)>=64:texts.append(ids[-64:])
assert len(texts)>=2048
def batch(i):return torch.tensor(texts[i*4:i*4+4],device='cuda')
# 仅训练前向与梯度，不用于生成、独立测试或 rollout
def load(m):return AutoModelForCausalLM.from_pretrained(m,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
donor=load(a).model
donor.layers=donor.layers[:4]
donor.norm=torch.nn.Identity()
donor.cuda()
B=load(z).cuda()
def act(i):return donor(input_ids=batch(i),use_cache=False).last_hidden_state.float()
mu=torch.stack([act(i).mean((0,1)) for i in range(32)]).mean(0)
def save(name,y):
 tmp=root/(name+'.tmp')
 torch.save(dict(step=512,config=c['config'],parent_sha=sha,rank=r,method=name,bridge={'linear.weight':T.cpu(),'linear.bias':y.detach().cpu()}),tmp)
 tmp.replace(root/(name+'.pt'))
save('center',b+(W-T)@mu)
bias=torch.nn.Parameter(b.clone())
opt=torch.optim.AdamW([bias],lr=0.001,weight_decay=0.)
def logits(h):
 hook=B.model.layers[3].register_forward_hook(lambda m,args,out:h.bfloat16())
 try:return B(batch_ids,use_cache=False,logits_to_keep=8).logits.float()
 finally:hook.remove()
print('init',r,sha,hashlib.sha256(data.read_bytes()).hexdigest(),flush=True)
for i in range(512):
 batch_ids=batch(i)
 h=act(i)
 with torch.no_grad():target=logits(F.linear(h,W,b)).log_softmax(-1)
 pred=logits(F.linear(h,T,bias)).log_softmax(-1)
 loss=F.kl_div(pred,target,log_target=True,reduction='sum')/32
 opt.zero_grad()
 loss.backward()
 assert torch.isfinite(loss) and torch.isfinite(bias.grad).all() and bias.grad.norm()>0
 opt.step()
 print(i+1,loss.item(),(bias-b).norm().item(),flush=True)
 if i+1 in (64,256,512):save('learn'+str(i+1),bias)
