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
        tot.update(windows=1,stable=len(s),ordinary=len(v),other=len(v)-len(s))
        for arm in 'ABCDEFG':
            picked=choose(arm,s,v,k)
            assert len(set(picked))==len(picked) and set(picked)<=set(v)
            tot[arm]+=len(picked)
            tot[arm+'_other']+=len(set(picked)-set(s))
        if start==0 and k==batch[0]:
            # 独立重建整棵树，再沿每个 reader 节点回溯，逐位置比对仅前缀编码。
            q=al.plan(ids)
            assert list(p.at_b)==list(q.at_b) and list(p.parents)==q.parents and list(p.ids)==q.ids
            base=[];buf=b''
            for j,t in enumerate(ids):
                if t==b.eos_token_id:
                    base+=al.encode_prefix(buf)+[a.eos_token_id];buf=b''
                else:buf+=al.bbytes[t]
                path=[];u=p.at_b[j]
                while u>=0:
                    path.append(int(p.ids[u]));u=p.parents[u]
                assert path[::-1]==base+(al.encode_prefix(buf) if buf else [])
                tot['prefix_checks']+=1
assert tot['windows']==256
print(json.dumps(tot))
Path('audit.json').write_text(json.dumps(tot))
