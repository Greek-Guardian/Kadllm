import regex as re
from bisect import bisect_left,bisect_right

def strata(al,seq,stable,valid):
    # 与首批审计一致，字节碎片按覆盖字符归类。只看窗口内同文档相邻位置。
    out={k:[] for k in ['digit_start','digit_next','digit_next_other','digit_next_stable','post_digit','punct_han','punct_space','han','latin','space']}
    allowed=set(stable)
    offset=0
    for part in al.parts(seq):
        pieces=[al.bbytes[x] for x in part]
        text=b''.join(pieces).decode()
        ends=[0]
        for c in text:ends.append(ends[-1]+len(c.encode()))
        types=[];n=0
        for p in pieces:
            t=text[bisect_right(ends,n)-1:bisect_left(ends,n+len(p))].strip()
            n+=len(p)
            types.append('space' if not t else 'digit' if t.isdecimal() else 'han' if re.fullmatch(r'\p{Han}+',t) else 'latin' if re.fullmatch(r'\p{Latin}+',t) else 'punct' if re.fullmatch(r'[\p{P}\p{S}]+',t) else 'other')
        for i,(x,y) in enumerate(zip(types,types[1:]),offset):
            if y in ('han','latin','space'):out[y].append(i)
            if x=='punct' and y in ('han','space'):out['punct_'+y].append(i)
            if x=='digit' and y!='digit':out['post_digit'].append(i)
            if y=='digit':
                if x=='digit':
                    out['digit_next'].append(i)
                    out['digit_next_stable' if i in allowed else 'digit_next_other'].append(i)
                else:out['digit_start'].append(i)
        offset+=len(part)+1
    assert set().union(*out.values())<=set(valid)
    return out
