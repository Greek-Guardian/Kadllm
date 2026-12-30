from strata import strata
from collections import Counter
c=Counter()
from long_relay import raw
from common_endpoints import Alignment
from transformers import AutoTokenizer
from select_pos import masks
from pathlib import Path
import json
a,b,old=[AutoTokenizer.from_pretrained(p) for p in ('cross-family-assets/Llama-3.2-3B','cross-family-assets/Qwen3.5-4B-Base','Qwen3-4B-Base')]
al=Alignment(a,b)
counts=[]
for r in raw('val'):
    ids=b.encode(old.decode(r['ids'],clean_up_tokenization_spaces=False),add_special_tokens=False)
    s,v=masks(ids,al.plan(ids),b.eos_token_id)
    c.update({k:len(vv) for k,vv in strata(al,ids,s,v).items()})
    counts.append((len(s),len(v)-len(s)))
assert len(counts)==120 and min(s for s,n in counts)>=16
print(len(counts),sum(s for s,n in counts),sum(n for s,n in counts))
Path('val_counts.json').write_text(json.dumps(counts))

print(c)
