import torch,os,hashlib,json
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
from common_endpoints import Alignment
from arch_helpers import branch_forward

def install(model):
 # 单请求、禁用前缀缓存。所有解码均由 vLLM 的调度器与 Qwen 后半段执行。
 a='models/Llama-3.2-3B'
 t=AutoTokenizer.from_pretrained(a);b=AutoTokenizer.from_pretrained('r8')
 al=Alignment(t,b)
 for word,i in b.get_added_vocab().items():
  if i not in al.bbytes and i not in b.all_special_ids:al.bbytes[i]=word.encode()
 ck=torch.load(os.environ['ARM']+'.pt',map_location='cpu',weights_only=True)
 assert tuple(ck['config']['cuts'])==(13,7)
 w,bias=[ck['bridge']['linear.'+k].float().cuda() for k in ('weight','bias')]
 m=AutoModelForCausalLM.from_pretrained(a,torch_dtype=torch.bfloat16,attn_implementation='sdpa').model
 m.layers=m.layers[:14];m.config.num_hidden_layers=14;m.norm=torch.nn.Identity();m.cuda().eval().requires_grad_(False)
 state={}
 original=model.forward
 emb=model.embed_input_ids
 def embed(ids,*args,**kwargs):
  state['ids']=ids
  return emb(ids,*args,**kwargs)
 model.embed_input_ids=embed
 def forward(input_ids,positions,intermediate_tensors=None,inputs_embeds=None,**kw):
  ids=input_ids if input_ids is not None else state['ids']
  tokens=ids.flatten().tolist()
  pos=positions[0] if positions.ndim==2 else positions
  start=int(pos[0]);assert pos.tolist()==list(range(start,start+len(tokens)))
  if not start:
   state['buf']=b'';state['prev']=[];state['cache']=DynamicCache(config=m.config)
  else:assert start==state['n']
  state['n']=start+len(tokens)
  # 非文本特殊词元统一投影到供体 EOS。记录出现次数。
  tokens=[z if z in al.bbytes else b.eos_token_id for z in tokens]
  if len(tokens)>1:
   plan=al.plan(tokens)
   h=branch_forward(m,[plan])[0,plan.at_b]
   # 记录接收端前缀。首次解码时单独建立供体原生 KV。
   state['base']=[];state['buf']=b''
   for z in tokens:
    if z==b.eos_token_id:
     state['base']+=al.encode_prefix(state['buf'])+[t.eos_token_id];state['buf']=b''
    else:state['buf']+=al.bbytes[z]
  else:
   if not start:state['base']=[]
   z=tokens[0]
   if z==b.eos_token_id:
    state['base']+=al.encode_prefix(state['buf'])+[t.eos_token_id];state['buf']=b''
   else:state['buf']+=al.bbytes[z]
   cur=state['base']+al.encode_prefix(state['buf'])
   old=state['prev'];k=0
   while k<min(len(old),len(cur)-1) and old[k]==cur[k]:k+=1
   if k<len(old):state['cache'].crop(k)
   h=m(torch.tensor([cur[k:]],device='cuda'),past_key_values=state['cache'],use_cache=True).last_hidden_state[0,-1:]
   state['prev']=cur
  x=torch.nn.functional.linear(h.float(),w,bias).bfloat16()
  return original(input_ids=None,positions=positions,intermediate_tensors=intermediate_tensors,inputs_embeds=x,**kw)
 model.forward=forward
 assert len(model.language_model.model.layers)==24
 return hashlib.sha256(Path(os.environ['ARM']+'.pt').read_bytes()).hexdigest()

def engine(key):
 from vllm import LLM
 os.environ['ARM']=key
 native=key in ('llama','qwen')
 p={'llama':'models/Llama-3.2-3B','qwen':'models/Qwen3.5-4B-Base'}.get(key,'r8')
 kw={} if key=='llama' else dict(limit_mm_per_prompt={'video':0,'image':0},gdn_prefill_backend='triton')
 llm=LLM(model=str(Path(p).resolve()),max_model_len=8192,max_num_batched_tokens=8192,max_num_seqs=1 if not native else 8,async_scheduling=False,enable_prefix_caching=False,enforce_eager=True,dtype='bfloat16',gpu_memory_utilization=.84 if native else .56,seed=1402,**kw)
 if not native:assert llm.apply_model(install)==[hashlib.sha256(Path(key+'.pt').read_bytes()).hexdigest()]
 return llm,AutoTokenizer.from_pretrained(p)
if __name__=='__main__':
 from vllm import SamplingParams
 llm,t=engine('grpo')
 for prompt in ['The capital of France is','小明有123个苹果，','The capital of France is']:
  ids=t.encode(prompt,add_special_tokens=False)
  y=llm.generate([dict(prompt_token_ids=ids)],SamplingParams(temperature=0,max_tokens=12,prompt_logprobs=1),use_tqdm=False)[0]
  print('TEST',len(y.prompt_logprobs),y.outputs[0].token_ids,y.outputs[0].text,flush=True)
