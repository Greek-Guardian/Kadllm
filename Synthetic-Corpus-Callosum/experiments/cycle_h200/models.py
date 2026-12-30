from settings import *
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoModelForImageTextToText
from common_endpoints import Alignment
def load(tag,dev):
 name=MODELS[tag];path=PARENT/'models'/name;cls=AutoModelForImageTextToText if tag=='Q' else AutoModelForCausalLM
 m=cls.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().requires_grad_(False).to(dev)
 stack=m.model.language_model if tag=='Q' else m.model
 return stack,m.lm_head
def tokenizer(tag):return AutoTokenizer.from_pretrained(PARENT/'models'/MODELS[tag],local_files_only=True)
def alignment(a,b):
 obj=Alignment(tokenizer(a),tokenizer(b))
 for tok,table in [(obj.a,obj.abytes),(obj.b,obj.bbytes)]:
  for word,i in tok.get_added_vocab().items():
   if i not in table and i not in tok.all_special_ids and tok.decode([i],clean_up_tokenization_spaces=False)==word:table[i]=word.encode()
 return obj
def truncate(stack,cap):
 stack.layers=stack.layers[:cap];stack.norm=torch.nn.Identity()
 if getattr(stack.config,'layer_types',None): stack.config.layer_types=stack.config.layer_types[:cap]
 stack.config.num_hidden_layers=cap
@torch.no_grad()
def paths_forward(stack,plans):
 # Each leaf is a real, independent token history. Causal-prefix hidden states
 # may be shared across descendants, including hybrid recurrent-layer donors.
 dev=next(stack.parameters()).device
 rows=[];refs=[];width=0
 for plan in plans:
  parent=list(map(int,plan.parents));nodes=list(map(int,plan.ids));leaves=set(range(len(nodes)))-set(parent)
  lookup={}
  for end in sorted(leaves):
   history=[];u=end
   while u>=0:history.append(u);u=parent[u]
   history.reverse();row=len(rows);rows.append([nodes[v] for v in history]);width=max(width,len(history))
   for pos,v in enumerate(history):lookup.setdefault(v,(row,pos))
  refs.append([lookup[int(v)] for v in plan.at_b])
 # Bound peak memory for long GRPO prompts with many BPE branches.
 targets=sorted((row,col,k,i) for k,rr in enumerate(refs) for i,(row,col) in enumerate(rr));storage=[{} for _ in refs];cursor=0
 for start in range(0,len(rows),8):
  block=rows[start:start+8];size=max(map(len,block))
  ids=torch.zeros((len(block),size),device=dev,dtype=torch.long)
  for n,v in enumerate(block):ids[n,:len(v)]=torch.tensor(v,device=dev)
  h=stack(input_ids=ids,use_cache=False).last_hidden_state
  while cursor<len(targets) and targets[cursor][0]<start+len(block):
   r,c,k,i=targets[cursor];storage[k][i]=h[r-start,c].clone();cursor+=1
 return [torch.stack([rr[i] for i in range(len(rr))]) for rr in storage]
def aligned(stack,plans,tag):
 if tag=='Q':return paths_forward(stack,plans)
 from arch_helpers import branch_forward
 h=branch_forward(stack,plans);return [h[k,list(p.at_b)] for k,p in enumerate(plans)]
