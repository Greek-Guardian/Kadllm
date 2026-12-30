from pieces import piece_plan
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from transformers import AutoTokenizer
from common_endpoints import Alignment
from relay_single_pass_train import SinglePassCorpus
from unittest.mock import patch
names=['Llama-3.2-3B','Qwen3.5-4B-Base']
a,b=[AutoTokenizer.from_pretrained(Path('cross-family-assets')/n) for n in names]
al=Alignment(a,b)
cor=SinglePassCorpus(SimpleNamespace(names=names,key='llama-qwen',aln=al))
c=Counter()
with patch('torch.distributed.get_world_size',return_value=8):
 for rank in range(8):
    idx=cor.indices(0,rank,256)
    orig=[]
    for i in range(0,len(idx),8):orig+=cor.plans(idx[i:i+8])
    for (k,i),plan in zip(idx,orig,strict=True):
        stable={int(j) for _,j in plan.pairs}
        ids=cor.data[k][i].tolist();p=piece_plan(al,ids)
        n=0
        for pos,(t,j) in enumerate(zip(ids,p.at_b,strict=True)):
            block=p.ids[n:j+1]
            if t==b.eos_token_id:assert block==[a.eos_token_id]
            else:
                assert b''.join(al.abytes[x] for x in block)==al.bbytes[t]
                c['unstable_split' if len(block)>1 else 'unstable_single']+=int(pos not in stable)
                c['ordinary']+=1;c['split']+=int(len(block)>1)
            n=j+1
        assert n==len(p.ids)
        c['windows']+=1
assert c['ordinary']==130909
print(c)
Path('cross_counts.json').write_text(json.dumps(c))
