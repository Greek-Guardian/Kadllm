from settings import *
import random,hashlib,collections
import numpy as np
from transformers import AutoTokenizer
from models import tokenizer
def make():
 toks=[tokenizer(k) for k in 'QLS'];q=toks[0];smoke='--smoke' in __import__('sys').argv
 if smoke:
  ar=[]
  for line in (PARENT/'phase512/train.jsonl').open():
   text=json.loads(line)['prompt'];ss=q.encode(text,add_special_tokens=False)
   if len(ss)>72:
    t=q.decode(ss[:72],clean_up_tokenization_spaces=False)
    if '\ufffd' not in t and t not in ar:ar.append(t)
   if len(ar)>=96:break
  rows=[dict(text=t,source='training_only_smoke') for t in ar];out=ROOT/'smoke_texts.jsonl'
 else:
  ds=ROOT/'cycledata';cycle=['zhwiki','zhweb','enwiki','enweb','zhwiki','zhweb','news','stories','zhwiki','zhweb','enwiki','enweb','zhwiki','zhweb','news','enweb']
  sources={k:np.memmap(ds/(k+'.bin'),mode='r',dtype='<i4').reshape(-1,512) for k in set(cycle)}
  assert all(v.shape==(10000,512) for v in sources.values());assert q.eos_token_id==248044
  seen=set();eos=q.eos_token_id
  def corpus(k):
   perm=list(range(10000));random.Random('cycle-811-'+k).shuffle(perm)
   for index in perm:
    item=sources[k][index].tolist();beg=0
    for end in [i for i,v in enumerate(item) if v==eos]+[len(item)]:
     # Never join separate docs or rows. Use disjoint 76-token windows only.
     for pos in range(beg,end-63,76):
      ids=item[pos:min(pos+76,end)]
      for trim in range(7):
       for left in range(min(trim,3)+1):
        ss=ids[left:len(ids)-(trim-left)]
        if not ss:continue
        t=q.decode(ss,clean_up_tokenization_spaces=False)
        if '\ufffd' not in t and q.encode(t,add_special_tokens=False)==ss:break
       else:continue
       break
      else:continue
      if len(t)<35 or len(t.strip())<30 or any(v in t for v in ('<|','<think>')):continue
      key=hashlib.sha256(t.encode()).hexdigest()
      if key in seen:continue
      sub=[tok.encode(t,add_special_tokens=False) for tok in toks]
      if min(map(len,sub))<36 or max(map(len,sub))>128 or any(tok.decode(v,clean_up_tokenization_spaces=False)!=t for tok,v in zip(toks,sub)):continue
      # A byte-common, stable endpoint requires exactly matching independent prefix tokenization.
      ends=[]
      import itertools
      for tok,v in zip(toks,sub):
       off=tok(t,add_special_tokens=False,return_offsets_mapping=True).offset_mapping
       ends.append({b for _,b in off[:-1] if b<len(t)})
      common=sorted(set.intersection(*ends));valid=0
      for cut in common:
       if cut<=0:continue
       if all(v[:len(pre)]==pre for tok,v in zip(toks,sub) for pre in [tok.encode(t[:cut],add_special_tokens=False)]):valid+=1
       if valid>=18:break
      if valid<18:continue
      seen.add(key);yield dict(text=t,source=k,original_row=index,offset=pos+left,raw_sha=key)
     beg=end+1
  streams={k:corpus(k) for k in sources};n=64+STEPS*BATCH+128
  rows=(next(streams[cycle[i%16]]) for i in range(n));out=ROOT/'texts.jsonl'
 temp=out.with_suffix('.tmp');count=0
 with temp.open('w') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n');count+=1
 temp.replace(out);atomic(out.with_suffix('.manifest.json'),dict(rows=count,sha=sha(out),source='phase512 prompts' if smoke else 'cycledata Qwen3.5 original, EOS and row bounded',train_steps=STEPS))
if __name__=='__main__':make()
