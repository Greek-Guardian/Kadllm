import os,sys,json
from data import *
def setup(m):
 import os,torch,numpy as np
 from multiprocessing.connection import Client
 c=Client(os.environ['SOCK'],family='AF_UNIX')
 orig=m.forward
 state={}
 def wrapper(*args,**kw):
  ids=kw.get('input_ids')
  if ids is None:ids=args[0]
  state['ids']=ids.flatten().tolist()
  return orig(*args,**kw)
 m.forward=wrapper
 def hook(layer,args,out):
  h,r=out
  c.send(state['ids'])
  z=torch.from_numpy(np.frombuffer(c.recv_bytes(),dtype='float32').copy()).view_as(h).to(h)
  return torch.zeros_like(h),z
 m.model.layers[17].register_forward_hook(hook)
 return True
def main():
 import torch
 from vllm import LLM,SamplingParams
 assert __import__('vllm').__version__.startswith('0.11.2')
 llm=LLM(model=str(Path('models/Llama-3.2-3B').resolve()),tensor_parallel_size=2,gpu_memory_utilization=.29,max_model_len=2048,max_num_seqs=1,max_num_batched_tokens=2048,enforce_eager=True,dtype='bfloat16',enable_prefix_caching=False,disable_custom_all_reduce=True,seed=1402)
 assert llm.apply_model(setup)==[True,True]
 tok=llm.get_tokenizer()
 def gen(i):
  ids=tok.encode(prompt(i),add_special_tokens=False)
  assert len(ids)+24<=2048
  y=llm.generate([dict(prompt_token_ids=ids)],SamplingParams(temperature=0,max_tokens=24,logprobs=1,stop=['\n'],include_stop_str_in_output=True),use_tqdm=False)[0].outputs[0]
  return dict(index=i,source=A[i][0],gold=A[i][2],text=y.text,finish=y.finish_reason,ids=list(y.token_ids),logp=[lp[t].logprob for t,lp in zip(y.token_ids,y.logprobs)],sha=M['bridge'])
 r=torch.load('reference.pt',weights_only=True,map_location='cpu')
 rows=[gen(i) for i in range(8)]
 assert gen(0)==rows[0]
 same=sum(int(int(x.argmax())==y['ids'][0]) for x,y in zip(r,rows))
 mae=sum(abs(float(x[y['ids'][0]])-y['logp'][0]) for x,y in zip(r,rows))/8
 print('GATE',same,mae,flush=True)
 lane=int(sys.argv[1])
 Path(f'dev{lane}.json').write_text(json.dumps(dict(same=same,mae=mae,rows=rows)))
 assert same>=7 and mae<.08
 Path(f'passed{lane}').touch()
 import time
 for _ in range(300):
  if Path('GO').exists():break
  time.sleep(2)
 assert Path('GO').exists()
 path=Path(f'lane{lane}.jsonl')
 with path.open('x',buffering=1) as f:
  for i in range(32+lane,512,2):print(json.dumps(gen(i)),file=f)
 Path(f'done{lane}').touch()
if __name__=="__main__":
 from engine import main as run
 run()
