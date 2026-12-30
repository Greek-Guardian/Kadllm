from models import *
from plans import unpack_row
import json
from transformers.models.llama import modeling_llama as ll
# 在初始化的训练样本上记录注意力统计，不做生成或任务评分
B,_=load('L','cuda')
stats=[];record=[]
def make_hook(i):
 def hook(m,args,kw):
  x=kw['hidden_states'] if 'hidden_states' in kw else args[0]
  if i in (0,4,8,12,16,17,18,19,20,24,27):
   norms=x.float().norm(dim=-1)[0]
   record.append([i,float(norms[0]),float(norms[1:].median())])
  cos,sin=kw['position_embeddings']
  shape=(*x.shape[:-1],-1,m.head_dim)
  q,k=ll.apply_rotary_pos_emb(m.q_proj(x).view(shape).transpose(1,2),m.k_proj(x).view(shape).transpose(1,2),cos,sin)
  a=(q.float()@ll.repeat_kv(k,m.num_key_value_groups).float().transpose(-2,-1))*m.scaling
  prob=a.masked_fill(torch.ones_like(a,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)[0,:,8:,:]
  stats.append([i,float(prob[:,:,0].mean()),float(prob[:,:,1].mean()),float((prob.argmax(-1)==0).float().mean())])
 return hook
for i,l in enumerate(B.layers):l.self_attn.register_forward_pre_hook(make_hook(i),with_kwargs=True)
with torch.no_grad(),open('sink.jsonl','x') as out:
 for i in range(64):
  ids,p=unpack_row(ROOT/'plans/QL'/('%05d.bin'%(i//32)),i%32)
  stats.clear();record.clear()
  B(input_ids=torch.tensor([ids.tolist()],device='cuda'),use_cache=False)
  print(json.dumps(dict(i=i,first=int(ids[0]),n=len(ids),shared=len(p.pairs),attention=stats,norms=record)),file=out,flush=True)
