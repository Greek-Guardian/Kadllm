"""仅用于 Gemma4/Qwen3.8 逐读者词元的连续供体轨迹。"""
from functools import lru_cache
from pathlib import Path
import json,re
from tokenizers import Tokenizer

def inverse():
    b=list(range(33,127))+list(range(161,173))+list(range(174,256))
    m=[i for i in range(256) if i not in b]
    return dict(zip(map(chr,b+list(range(256,256+len(m)))),b+m))

class Codec:
    def __init__(self,path):
        p=Path(path)/'tokenizer.json'
        self.t=Tokenizer.from_file(str(p))
        spec=json.loads(p.read_text())
        self.gemma=spec['decoder']['type']=='Sequence'
        self.special={x['id']:x['content'] for x in spec['added_tokens'] if x['special']}
        self.bos=2 if self.gemma else self.t.token_to_id('<bos>')
        self.eos=1 if self.gemma else 200001
        if not self.gemma:
            assert 'Muse-Glimmer' in str(path)
            self.bos=200000
        assert self.bos in self.special and self.eos in self.special
        inv=inverse()
        if self.gemma:
            self.byte=[self.t.token_to_id('<0x%02X>'%i) for i in range(256)]
        else:
            self.byte=[self.t.token_to_id(c) for c in sorted(inv,key=inv.get)]
        assert len(set(self.byte))==256 and None not in self.byte
        self.inv=inv

    def raw(self,i):
        s=self.t.id_to_token(i)
        if i in self.special:return self.special[i].encode()
        if self.gemma:
            if re.fullmatch(r'<0x[0-9A-F]{2}>',s):return bytes([int(s[3:5],16)])
            return s.replace('▁',' ').encode()
        return bytes(self.inv[c] for c in s)

    def encode(self,b):
        try:
            a=self.t.encode(b.decode('utf8'),add_special_tokens=False).ids
            if a and b''.join(map(self.raw,a))==b:return a
        except UnicodeDecodeError:pass
        return [self.byte[v] for v in b]

class Pieces:
    def __init__(self,donor,reader):
        self.a,self.b=donor,reader

    @lru_cache(maxsize=300000)
    def part(self,i):
        if i==self.b.eos:return (self.a.eos,)
        b=self.b.raw(i)
        ids=self.a.encode(b)
        assert ids and b''.join(map(self.a.raw,ids))==b
        return tuple(ids)

    def plan(self,tokens):
        ids=[] if self.a.bos is None else [self.a.bos]
        ends=[];valid=[]
        for j,i in enumerate(tokens):
            ids.extend(self.part(i))
            ends.append(len(ids)-1)
            if i not in self.b.special:valid.append(j)
        if not valid:raise ValueError('没有有效读者位置')
        return ids,ends,valid
