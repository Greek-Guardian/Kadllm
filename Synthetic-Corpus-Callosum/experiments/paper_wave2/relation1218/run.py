import os,json,random,sys
from transformers import AutoTokenizer
path=os.getenv('RELAY_Q84_READER','models/Qwen3-4B-Base')
tok=AutoTokenizer.from_pretrained(path)
enc=lambda s:tok.encode(s,add_special_tokens=False)
lane=int(sys.argv[1])
def family(i):
 r=random.Random(121800+i)
 names,colors=[[x for x in r.sample(pool,len(pool)) if len(enc(' '+x))==1][:4] for pool in ['Alice Bob David Tom John Emma Rose Jack Mary Ben Kate James Paul Anne Mark Mike'.split(),'red blue green white black brown pink yellow'.split()]]
 template=['The {} badge belongs to {}.','The {} car was rented by {}.'][i%2]
 obj=['badge','car'][i%2]
 order=list(range(4))
 r.shuffle(order)
 if i//2%2: order.reverse()
 prefix='Answer the question using only the passage. Give only the short answer.\nPassage: The purple '+obj+' belongs to Sam.\nQuestion: What color is Sam’s '+obj+'?\nAnswer: purple\nPassage: '
 worlds=[]
 for k in range(3):
  c=colors.copy()
  c[0],c[k]=c[k],c[0]
  passage=prefix+' '.join(template.format(c[j],names[j]) for j in order)
  pos=len(enc(passage.split(names[0])[0]+names[0]))-1
  prompts=[passage+'\nQuestion: What color is '+names[j]+'’s '+obj+'?\nAnswer:' for j in (0,3)]
  for p in prompts:
   assert enc(p)[pos]==enc(' '+names[0])[0] and enc(p)[:pos+1]==enc(passage.split(names[0])[0]+names[0])
   assert all(enc(p+' '+v)==enc(p)+enc(' '+v) for v in colors)
  worlds.append(prompts)
 for q in range(2):
  a,b,c=[enc(w[q]) for w in worlds]
  assert sorted(a)==sorted(b)==sorted(c) and all(sum(x!=y for x,y in zip(a,z))==2 for z in [b,c])
 return worlds,pos,colors,order
cases={i:family(i) for i in range(lane,512,8)}
json.dump(cases,open('cases%d.json'%lane,'w'))
print('validated',len(cases),flush=True)
from vllm import LLM,SamplingParams
engine=LLM(model=path,enforce_eager=True,enable_prefix_caching=False,max_model_len=512,max_num_seqs=1,gpu_memory_utilization=.48,dtype='bfloat16',enable_chunked_prefill=False)
sp=SamplingParams(temperature=0,max_tokens=1,logprobs=20)
def install(model):
 import torch
 state=model.relstate={}
 def hook(layer,args,out):
  if state['depth']!=layer.depth: return
  h,res=out
  assert len(h)==state['length']
  p=state['pos']
  x=(h[p]+res[p]).float()
  arm=state['arm']
  state['calls']+=1
  if arm in ['base','wrong','third']:
   state[arm]=x
   return
  assert torch.equal(x,state['base'])
  y=state.get(arm,x)
  d=state['wrong']-x
  if arm=='random':
   g=torch.Generator(device=x.device).manual_seed(state['seed'])
   v=torch.randn(x.shape,generator=g,device=x.device)
   y=x+v*d.norm()/v.norm()
  if arm=='energy':
   v=state['third']-x
   y=x+v*d.norm()/v.norm().clamp_min(1e-8)
  h[p].copy_(y)
  res[p].zero_()
  state['norm']=(y-x).norm().item()
 for j in (8,16,24):
  layer=model.model.layers[j-1]
  layer.depth=j
  layer.register_forward_hook(hook)
 return len(model.model.layers)
print(engine.apply_model(install))
with open('raw%d.jsonl'%lane,'x',buffering=1) as f:
 for i,(worlds,pos,colors,order) in cases.items():
  for depth in (16,8,24):
   for q in (0,1):
    for arm,k in [('base',0),('wrong',1),('third',2),('self',0),('transfer',0),('foil',0),('energy',0),('random',0)]:
     ids=enc(worlds[k][q])
     cfg=dict(depth=depth,pos=pos,length=len(ids),arm=arm,seed=i,calls=0,norm=0.)
     def setup(m,cfg=cfg):
      s=m.relstate
      s.update(cfg)
      if cfg['arm']=='transfer':s['transfer']=s['wrong']
      if cfg['arm']=='foil':s['foil']=s['third']
     engine.apply_model(setup)
     o=engine.generate([dict(prompt_token_ids=ids)],sp,use_tqdm=False)[0].outputs[0]
     calls,norm=engine.apply_model(lambda m:(m.relstate['calls'],m.relstate['norm']))[0]
     assert calls==1
     print(json.dumps([i,depth,q,arm,o.token_ids[0],o.text,norm,[enc(' '+v)[0] for v in colors],{a:b.logprob for a,b in o.logprobs[0].items()}]),file=f)
