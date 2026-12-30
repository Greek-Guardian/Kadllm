from settings import *
from models import alignment,tokenizer
import numpy as np,random,collections
def main():
 train=(ROOT/'texts.jsonl');rows=[json.loads(s) for s in train.open()];sources={r['source'] for r in rows};assert len(sources)==6
 anchors=open(ROOT/'train_digest.txt','w');anchors.write(sha(train)+'\n');anchors.close()
 toks={k:tokenizer(k) for k in 'LQS'};alns={e:alignment(*e) for e in EDGES};result=[];seen={r['raw_sha'] for r in rows}
 q=toks['Q']
 for source in sorted(sources):
  flat=np.memmap(ROOT/'cycledata'/(source+'.bin'),mode='r',dtype='<i4')
  ends=np.flatnonzero(flat==q.eos_token_id);occupied=set()
  for r in rows:
   if r['source']==source:occupied.add(int(np.searchsorted(ends,r['original_row']*512+r['offset'])))
  docs=[i for i in range(1,len(ends)) if i not in occupied and ends[i]-ends[i-1]>90]
  random.Random('holdout-cycle-902-'+source).shuffle(docs);used=0
  for d in docs:
   start=int(ends[d-1])+1;end=int(ends[d])
   for off in range(0,min(120,end-start-64),4):
    v=flat[start+off:start+off+72].tolist();s=q.decode(v,clean_up_tokenization_spaces=False);h=hashlib.sha256(s.encode()).hexdigest()
    if h in seen or '\ufffd' in s or len(s.strip())<35 or '<|' in s:continue
    ids={k:t.encode(s,add_special_tokens=False) for k,t in toks.items()}
    if ids['Q']!=v or min(map(len,ids.values()))<36 or max(map(len,ids.values()))>128 or any(toks[k].decode(x,clean_up_tokenization_spaces=False)!=s for k,x in ids.items()):continue
    try:good=all(sum(int(j)<len(ids[e[1]])-1 for _,j in a.plan(ids[e[1]]).pairs)>=16 for e,a in alns.items())
    except (ValueError,KeyError,AssertionError):good=False
    if not good:continue
    result.append(dict(text=s,source=source,stream_doc=d,span=[start+off,start+off+72],sha=h));seen.add(h);used+=1;break
   if used==16:break
  assert used==16,(source,used,len(docs))
 atomic(ROOT/'heldout96.json',result)
if __name__=='__main__':main()
