from fit import *
from torch.nn import functional as F
# 仅接力层训练。收集好的供体激活与 MSE 使用相同样本，打乱顺序单列。
init=torch.load('random.pt',map_location='cpu',weights_only=True)['bridge']
model=AutoModelForImageTextToText.from_pretrained(B,**kw)
stack=model.model.language_model
stack.layers=stack.layers[8:]
stack.config.layer_types=stack.config.layer_types[8:]
stack.config.num_hidden_layers=len(stack.layers)
for i,layer in enumerate(stack.layers):
 for m in layer.modules():
  if hasattr(m,'layer_idx'):m.layer_idx=i
head=model.lm_head
del model
stack.requires_grad_(False).eval().cuda();head.requires_grad_(False).eval().cuda()
bridge=torch.nn.Linear(3072,2560).cuda()
bridge.load_state_dict({k.split('.')[-1]:v for k,v in init.items()})
opt=torch.optim.AdamW(bridge.parameters(),lr=3e-4,weight_decay=0.)
rows=json.load(open('train_ids.json'))
files=sorted(Path('cachefit').glob('*.pt'))
g=torch.Generator().manual_seed(1402)
out=Path('ce_state.pt');start=0
if out.exists():
 c=torch.load(out,map_location='cpu',weights_only=True);bridge.load_state_dict(c['bridge']);opt.load_state_dict(c['opt']);start=c['step']
for i in range(2000):
 if i%128==0:order=torch.randperm(128,generator=g).tolist()
 if i<start:continue
 j=order[i%128];x=torch.load(files[j],weights_only=True)[0].cuda()
 ids=torch.tensor([z[1:] for _,z in rows[16*j:16*j+16]],device='cuda')
 opt.zero_grad()
 cost=0.
 for a,b in zip(x.chunk(4),ids.chunk(4)):
  z=stack(inputs_embeds=bridge(a.float()).bfloat16(),use_cache=False).last_hidden_state
  loss=F.cross_entropy(head(z).flatten(0,1).float(),b.flatten())/4
  loss.backward();cost+=loss.item()
 torch.nn.utils.clip_grad_norm_(bridge.parameters(),1.,error_if_nonfinite=True);opt.step()
 if i%20==0:print(i+1,cost,flush=True)
 if (i+1)%100==0:
  torch.save(dict(bridge=bridge.state_dict(),opt=opt.state_dict(),step=i+1),'ce.tmp');Path('ce.tmp').replace(out)
save('ce',bridge.weight,bridge.bias)
