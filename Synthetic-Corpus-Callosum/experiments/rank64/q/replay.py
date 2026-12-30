"""独立单臂推理。输入 JSONL 只含 id, prompt (token IDs), limit。"""
import argparse,json,hashlib,re,sys
from pathlib import Path
sys.modules['torchvision']=sys.modules['torchaudio']=None
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
p=argparse.ArgumentParser()
for k in ['donor','reader','bridge','requests','out','device']:
 p.add_argument('--'+k, required=True)
a=p.parse_args()
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision('highest')
dev=a.device
tok=AutoTokenizer.from_pretrained(a.reader)
assert tok.get_vocab()==AutoTokenizer.from_pretrained(a.donor).get_vocab()
def load(path):
 return AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval()
A=load(a.donor).model
assert len(A.layers)==36
A.layers=A.layers[:4]
A.norm=torch.nn.Identity()
M=load(a.reader)
B=M.model
assert len(B.layers)==36
B.layers=B.layers[4:]
B.embed_tokens=None
for m in (A,B):
 m.config.num_hidden_layers=len(m.layers)
 m.config.layer_types=['full_attention']*len(m.layers)
 for j,l in enumerate(m.layers):l.self_attn.layer_idx=j
A.float().to(dev)
M.float().to(dev)
from safetensors.torch import load_file
d=load_file(a.bridge)
U,V,b=[d[k].float().to(dev) for k in ('U','V','bias')]
assert U.shape==(2560,64) and V.shape==(64,4096) and b.shape==(2560,)
counts=[0]*36
def count(j):
 def hook(*args):counts[j]+=1
 return hook
for j,l in enumerate([*A.layers,*B.layers]):l.register_forward_hook(count(j))
def step(ids,ca=None,cb=None,mode='real'):
 x=A(input_ids=torch.tensor([ids],device=dev),past_key_values=ca,use_cache=True)
 h=torch.nn.functional.linear(x.last_hidden_state,V)
 assert h.shape[-1]==64
 if mode=='zero':h.zero_()
 if mode=='reverse':h=h.flip(-1)
 z=torch.nn.functional.linear(h,U,b)
 y=B(inputs_embeds=z,past_key_values=cb,use_cache=True)
 logits=M.lm_head(y.last_hidden_state[:,-1]).log_softmax(-1)
 return logits,x.past_key_values,y.past_key_values
with open(a.out,'x') as f:
 for line in open(a.requests):
  r=json.loads(line)
  assert set(r)=={'id','prompt','limit'}
  ids=r['prompt']
  ca=cb=None
  out=[];audit=[]
  for i in range(r['limit']):
   lp,ca,cb=step(ids if i==0 else out[-1:],ca,cb)
   assert ca.get_seq_length()==cb.get_seq_length()==len(ids)+i
   v=int(lp.argmax())
   if i<8 and r['id'].startswith('pilot'):
    cold=step(ids+out)[0]
    diff=abs(float(lp[0,v]-cold[0,v]))
    assert int(cold.argmax())==v and diff<=.08
    audit.append(diff)
   out.append(v)
   if v==tok.eos_token_id or (len(out)%8==0 and re.search(r'####[ \t]*[^\n]+\n|\nQuestion:',tok.decode(out,skip_special_tokens=True))):break
  neg={}
  if r['id'].startswith('pilot'):
   base=step(ids)[0]
   for mode in ['zero','reverse']:
    q=step(ids,mode=mode)[0]
    neg[mode]=[int(base.argmax()),int(q.argmax()),float((base.exp()*(base-q)).sum())]
  assert min(counts)>0 and min(counts)==max(counts)
  print(json.dumps(dict(id=r['id'],tokens=out,checks=audit,controls=neg,calls=counts)),file=f,flush=True)
