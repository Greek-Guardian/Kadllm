"""单臂复验。参数为模型根目录、桥 npz、归档中单题 JSON、生成步数。"""
import sys, hashlib, json
from pathlib import Path
import torch, numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
from common_endpoints import Alignment
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoModelForImageTextToText
root,weights,item=map(Path,sys.argv[1:4])
steps=int(sys.argv[4])
assert hashlib.sha256(weights.read_bytes()).hexdigest()=='747887eec22a30c58698193262e09aa242b2f13321d6ea096b6c9b228e1d4903'
d=np.load(weights,allow_pickle=False)
U,V,b=[torch.as_tensor(d[k]) for k in ('U','V','b')]
assert (U.shape,V.shape,b.shape)==((2560,64),(64,3072),(2560,))
paths=[root/x for x in ['Llama-3.2-3B','Qwen3.5-4B-Base']]
donor,t=map(AutoTokenizer.from_pretrained,paths)
al=Alignment(donor,t)
for token,i in t.get_added_vocab().items():
 if i not in al.bbytes and i not in t.all_special_ids:al.bbytes[i]=token.encode()
def read(cls,path):return cls.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa').eval()
A=read(AutoModelForCausalLM,paths[0]).model
A.layers=A.layers[:14];A.norm=torch.nn.Identity();A.config.num_hidden_layers=14
A.float()
m=read(AutoModelForImageTextToText,paths[1])
B=m.model.language_model;head=m.lm_head
B.layers=B.layers[8:]
B.config.layer_types=B.config.layer_types[8:]
B.config.num_hidden_layers=len(B.layers)
for j,layer in enumerate(B.layers):
 for sub in layer.modules():
  if hasattr(sub,'layer_idx'):sub.layer_idx=j
del m
B.float();head.float()
def forbid(*args):raise RuntimeError('reader embedding bypass')
B.embed_tokens.register_forward_pre_hook(forbid)
F=torch.nn.functional
@torch.inference_mode()
def generate(ids):
 p=al.plan(ids)
 hist=al.encode_prefix(b''.join(al.bbytes[i] for i in ids))
 assert p.ids[:len(hist)]==hist
 mask=torch.zeros((1,1,len(p.ids),len(p.ids))).masked_fill_(~torch.tensor(p.mask()),float('-inf'))
 o=A(torch.tensor([p.ids]),position_ids=torch.tensor([p.depths]),attention_mask=mask,use_cache=True)
 h=o.last_hidden_state[:,p.at_b]
 ka=o.past_key_values;ka.crop(len(hist));kb=None
 out=[]
 for step in range(steps):
  if step:
   new=al.encode_prefix(b''.join(al.bbytes[i] for i in ids+out))
   n=min(len(new),len(hist))
   while hist[:n]!=new[:n]:n-=1
   assert 0<n<len(new)
   ka.crop(n)
   o=A(torch.tensor([new[n:]]),past_key_values=ka,use_cache=True)
   h=o.last_hidden_state[:,-1:];ka=o.past_key_values;hist=new
  channel=F.linear(h,V)
  assert channel.size(-1)==64
  z=F.linear(channel,U,b)
  y=B(inputs_embeds=z,past_key_values=kb,use_cache=True)
  kb=y.past_key_values
  logits=head(y.last_hidden_state[:,-1])
  out.append(int(logits.argmax(-1).item()))
  if out[-1]==t.eos_token_id:break
  if len(out)%8==0:
   import re
   if re.search(r'####[ \t]*[^\n]+\n|\nQuestion:',t.decode(out,skip_special_tokens=True)):break
 return out
print(json.dumps(generate(json.loads(item.read_text())['prompt'])))
