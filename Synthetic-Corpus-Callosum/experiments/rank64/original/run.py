"""双端增量生成与独立冷算对照，逐题保存。"""
import sys,time,json,hashlib,os
sys.modules["torchvision"]=sys.modules["torchaudio"]=None
import common,key,torch
from pathlib import Path as P
from transformers import AutoTokenizer,AutoModelForCausalLM
from arch_helpers import branch_forward
from common_endpoints import Alignment
F=torch.nn.functional
L=sys.argv[1]=='L'
lane=int(sys.argv[2])
out=P('fiber')/sys.argv[3]
common.check()
paths=[P("models")/n for n in key.names] if L else [P('../q84')/('Qwen3-'+s+'B-Base') for s in ('8','4')]
a,t=map(AutoTokenizer.from_pretrained,paths)
key.paths=paths
data=json.load(open('inputs.json'))
if L:
 al=Alignment(a,t)
 for token,i in t.get_added_vocab().items():
  if i not in al.bbytes and i not in t.all_special_ids:al.bbytes[i]=token.encode()
 path='../attrib1219/kl.pt'
 assert common.sha(path)=='10fb063d645757827a858532ceaabf3f07651d8d039e6d08670c3a1dd8ce9dab'
 kl=common.load(path)
 assert kl['step']==5000 and 'grpo' not in kl and tuple(kl['config']['cuts'])==(13,7)
 wb=[kl['bridge']['linear.'+k] for k in ['weight','bias']]
 assert common.load('d14-r8.pt')['config']['cuts']==(13,7)
else:
 assert a.get_vocab()==t.get_vocab()
 p='../q84/best.pt'
 assert common.sha(p)=='2a034348c1795d47c76741555cac6576665e7177a032efa674438fc3295ca8b0'
 wb=[common.load(p)['bridge']['linear.'+k] for k in ['weight','bias']]
gp='d14-r8.pt' if L else 'fiber/q-grpo.pt'
assert common.sha(gp)==('78e9a69c36f1c68da12692b41e49ec3ee1a662acc8663c9afe9f8946aabba2b0' if L else '7843ddf10e5b47c4521ba75856a9fed49bbfd9273ec6277c101f91d7a9bace42')
gd=common.load(gp)
assert list(gd['config']['cuts'])==([13,7] if L else [3,3])
gw=[gd['bridge']['linear.'+k].float().cuda() for k in ['weight','bias']]
wb=[v.cuda().float() for v in wb]
print('tokens',[(u.bos_token_id,u.eos_token_id,u.all_special_ids) for u in (a,t)])
def rows():
 for task in ['gsm8k','squad']:
  seen=set()
  for i,(k,q,g,s,ctx) in enumerate(data[task]):
   group=ctx or q
   if group in seen:continue
   seen.add(group)
   ids=t.encode(s,add_special_tokens=False)
   if not L:assert ids==a.encode(s,add_special_tokens=False)
   if len(ids)>1152:continue
   yield task,i,hashlib.sha256(group.encode()).hexdigest(),ids
R=list(rows())
def take(lo,hi):
 return [x for t in ('gsm8k','squad') for x in [v for v in R if v[0]==t][lo:hi]]
dev=take(0,4)
cal=take(4,20)
test=take(64,320)
assert len(test)==512 and len(set(x[2] for x in dev+cal+test))==552
protocol=[L,dev,cal,test,common.sha(__file__),common.sha('inputs.json')]
sig=hashlib.sha256(json.dumps(protocol).encode()).hexdigest()
print(sig)
def load(i):
 return (key.load(i)[0] if L else AutoModelForCausalLM.from_pretrained(paths[i],dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()).requires_grad_(False)
A=load(0).model
A.layers=A.layers[:14 if L else 4]
A.norm=torch.nn.Identity()
A.config.num_hidden_layers=len(A.layers)
model=load(1)
B=model.model.language_model if L else model.model
cut=8 if L else 4
import copy
N=copy.deepcopy(B)
N.layers=N.layers[:cut]
N.norm=torch.nn.Identity()
B.layers=B.layers[cut:]
for m in (N,B):
 if getattr(m.config,'layer_types',None) is not None:m.config.layer_types=m.config.layer_types[:cut] if m is N else m.config.layer_types[cut:]
 m.config.num_hidden_layers=len(m.layers)
 for j,block in enumerate(m.layers):
  for mod in block.modules():
   if hasattr(mod,'layer_idx'):mod.layer_idx=j
def prep(ids):
 u=torch.tensor([ids],device='cuda')
 if L:
  p=al.plan(ids)
  x=branch_forward(A,[p])[:,p.at_b].float()
 else:x=A(u,use_cache=False).last_hidden_state.float()
 y=N(u,use_cache=False).last_hidden_state.float()
 z=F.linear(x,*wb)
 return z,y,F.linear(x,*gw)
def lp(z):
 h=B(inputs_embeds=z.bfloat16(),use_cache=False).last_hidden_state[:,-1]
 return model.lm_head(h).float().log_softmax(-1)
# 只对八个开发锚验收，每题切换到对照桥后独立重建两端缓存。
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
del N
torch.cuda.empty_cache()
A.float()
model.float()
torch.cuda.empty_cache()
def tensor(v):return torch.tensor(v,device='cuda')
def pre(ids,cache):
 if L:
  p=al.plan(ids)
  aa=al.encode_prefix(b''.join(al.bbytes[i] for i in ids))
  assert p.ids[:len(aa)]==aa and p.at_b[-1]==len(aa)-1
  mask=torch.zeros((1,1,len(p.ids),len(p.ids)),device='cuda').masked_fill_(~tensor(p.mask()),float('-inf'))
  o=A(tensor([p.ids]),position_ids=tensor([p.depths]),attention_mask=mask,use_cache=cache)
  x=o.last_hidden_state[:,p.at_b]
  if cache:o.past_key_values.crop(len(aa))
 else:
  aa=ids
  o=A(tensor([ids]),use_cache=cache)
  x=o.last_hidden_state
 return aa,x,o.past_key_values
# 全 FP32，不复用跨请求缓存。
import re,math,decimal,string,numpy as np
phase=sys.argv[4]
assert not L
ck='q29/latest.pt'
assert common.sha(ck)==P('q29/latest.sha').read_text().strip()
d=common.load(ck)
assert d['step']==10000 and [g['weight_decay'] for g in d['optim']['param_groups']]==[.01,0.]
left,right,bias=[d['bridge'][k].float().cuda() for k in ('U','V','bias')]
assert left.shape[1]==right.shape[0]==64
sig+=common.sha(ck)+common.sha(p)
arms=['full','uv64']
bs=len(arms)
def encode(ids):
 return al.encode_prefix(b''.join(al.bbytes[i] for i in ids)) if L else ids[:]
def clean(s):
 return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
def grade(task,gold,text):
 text=text.split('\nQuestion:')[0]
 if task=='gsm8k':
  m=re.search(r'####[ \t]*(-?\d[\d,]*(?:\.\d+)?)',text)
  return (m[1],decimal.Decimal(m[1].replace(',',''))==decimal.Decimal(str(gold))) if m else ('',False)
 m=re.search(r'####[ \t]*([^\n]+)',text)
 return (m[1],any(clean(m[1])==clean(g) for g in gold)) if m else ('',False)
def execute(r,seed,audit):
 task,i,g,ids=r
 limit=256 if task=='gsm8k' else 160
 def bstep(x,offset,cache,kv=None):
  z=torch.cat([F.linear(x[:1],*wb),F.linear(F.linear(x[-1:],right),left,bias)])
  o=B(inputs_embeds=z,use_cache=cache,past_key_values=kv)
  return model.lm_head(o.last_hidden_state[:,-1]).float().log_softmax(-1),o.past_key_values
 seq=[ids[:] for _ in arms]
 result=[[] for _ in arms]
 stopped=['']*bs
 logs=[]
 st=time.monotonic()
 for j in range(limit):
  step=time.monotonic()
  if not j:
   aa,h,ka=pre(ids,True)
   ka.batch_repeat_interleave(bs)
   histories=[aa[:] for _ in arms]
   addr=[list(range(len(aa))) for _ in arms]
   hits=[0]*bs;roll=[0]*bs;added=[len(aa)]*bs
   p,kb=bstep(h,0,True)
  else:
   width=ka.get_seq_length()
   hits=[];roll=[];added=[];suffix=[]
   for k,v in enumerate(seq):
    a2=encode(v)
    old=histories[k]
    n=min(len(a2),len(old))
    while old[:n]!=a2[:n]:n-=1
    assert 0<n<len(a2)
    hits.append(n);roll.append(len(old)-n);added.append(len(a2)-n)
    histories[k]=a2
    suffix.append(a2[n:])
    addr[k]=addr[k][:n]+list(range(width,width+added[-1]))
   m=max(added)
   mask=np.zeros((bs,1,m,width+m),dtype=np.bool_)
   for k,pos in enumerate(addr):
    mask[k,0,:,pos[:hits[k]]]=True
    mask[k,0,:,width:width+added[k]]=np.tri(m,added[k],dtype=bool)
   mask=torch.zeros(mask.shape,device='cuda').masked_fill_(~tensor(mask),float('-inf'))
   o=A(tensor([z+[0]*(m-len(z)) for z in suffix]),position_ids=tensor(hits)[:,None]+torch.arange(m,device='cuda'),attention_mask=mask,past_key_values=ka,use_cache=True)
   ka=o.past_key_values
   assert ka.get_seq_length()==width+m
   h=o.last_hidden_state[torch.arange(bs,device='cuda'),tensor(added)-1][:,None]
   assert kb.get_seq_length()==len(ids)+j-1
   p,kb=bstep(h,len(ids)+j-1,True,kb)
  assert kb.get_seq_length()==len(ids)+j and torch.isfinite(p).all()
  tokens=p.argmax(-1).tolist()
  row=dict(j=j,a=hits,rollback=roll,add=added,b=len(ids)+j-1 if j else 0,badd=1 if j else len(ids),sec=time.monotonic()-step)
  if audit and j<8:
   tick=time.monotonic()
   cold=[];fresh={}
   for k,v in enumerate(seq):
    if tuple(v) not in fresh:fresh[tuple(v)]=pre(v,False)
    avec,u,_=fresh[tuple(v)]
    assert avec==histories[k]
    cold.append(u)
   q,_=bstep(torch.cat(cold),0,False)
   delta=(p-q).gather(1,p.argmax(-1,keepdim=True)).abs().flatten()
   row.update(peak=float(delta.max()),cold=q.argmax(-1).tolist(),inc=tokens,delta=delta.tolist(),cold_sec=time.monotonic()-tick)
   print(task,i,j,row['peak'],row['sec'],row['cold_sec'])
   if tokens!=row['cold'] or row['peak']>.08:
    (out/f'failed{lane}.json').write_text(json.dumps(row))
    raise ValueError('KV')
  logs.append(row)
  for k,v in enumerate(tokens):
   if not stopped[k]:
    result[k].append(v)
    if v==t.eos_token_id:stopped[k]='eos'
    elif (j+1)%8==0:
     s=t.decode(result[k])
     if re.search(r'####[ \t]*[^\n]+\n|\nQuestion:',s):stopped[k]='boundary'
   seq[k].append(v if not stopped[k] else 198)
  if all(stopped) and (not audit or j>=7):break
 outputs=[]
 for k,vals in enumerate(result):
  s=t.decode(vals,skip_special_tokens=True)
  pred,correct=grade(task,data[task][i][2],s)
  grams=list(zip(vals,vals[1:],vals[2:],vals[3:]))
  outputs.append(dict(arm=arms[k],tokens=vals,raw=t.decode(vals),pred=pred,correct=correct,finish=stopped[k] or 'limit',rep4=1-len(set(grams))/len(grams) if grams else 0))
 return dict(sig=sig,task=task,i=i,g=g,prompt=ids,seed=seed,results=outputs,logs=logs,seconds=time.monotonic()-st)
def item(r,seed,audit=False):
 path=out/f'{r[0]}-{r[1]}-{seed}.json'
 receipt=path.with_suffix('.sha')
 if path.exists() and receipt.exists():
  assert common.sha(path)==receipt.read_text()
  d=json.loads(path.read_text())
  assert d['sig']==sig and d['prompt']==r[3] and d['seed']==seed and d['g']==r[2] and len(d['results'])==bs
  print('skip',path)
  return d
 d=execute(r,seed,audit)
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(d))
 tmp.replace(path)
 tmp.write_text(common.sha(path))
 tmp.replace(receipt)
 print('done',path,d['seconds'])
 return d
if phase=='pilot':
 r=dev[lane]
 d=item(r,1221,True)
 assert item(r,1221,True)==d
elif phase=='formal':
 control=json.loads((out/'approved.json').read_text())
 assert control['sig']==sig
 for r in take(64,64+control['count'])[lane::8]:
  item(r,1221)
else:raise ValueError(phase)
(out/f'{phase}{lane}.ok').touch()
