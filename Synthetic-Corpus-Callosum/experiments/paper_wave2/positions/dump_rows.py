import collections,json
from pathlib import Path
from types import SimpleNamespace
from transformers import AutoTokenizer
from common_endpoints import Alignment
from relay_single_pass_train import SinglePassCorpus
from select_pos import choose,masks
from unittest.mock import patch
names=['Llama-3.2-3B','Qwen3.5-4B-Base']
a,b=[AutoTokenizer.from_pretrained(Path('cross-family-assets')/n) for n in names]
al=Alignment(a,b)
cor=SinglePassCorpus(SimpleNamespace(names=names,key='llama-qwen',aln=al))
tot=collections.Counter()
with patch('torch.distributed.get_world_size',return_value=8):
 for rank in range(8):
    idx=cor.indices(0,rank,256)
    for start in range(0,len(idx),8):
     batch=idx[start:start+8]
     for k,p in zip(batch,cor.plans(batch)):
        ids=cor.data[k[0]][k[1]].tolist()
        s,v=masks(ids,p,b.eos_token_id)
        text=b''.join(al.bbytes[t] if t!=b.eos_token_id else b'\n' for t in ids).decode()
        lengths=[len(al.bbytes[t]) if t!=b.eos_token_id else 1 for t in ids]
        ends=set();off=0
        from common_endpoints import intersect_ends
        for part in al.parts(ids):
            if part:
                pieces=[al.bbytes[t] for t in part]
                donor=a.encode(b''.join(pieces).decode(),add_special_tokens=False)
                ends.update(off+j for i,j in intersect_ends([al.abytes[t] for t in donor],pieces))
            off+=len(part)+1
        assert set(s)<=ends
        print(json.dumps([k,text,lengths,sorted(set(v)-set(s)),sorted(ends-set(s)),sorted(set(range(512))-set(v))],ensure_ascii=False))
