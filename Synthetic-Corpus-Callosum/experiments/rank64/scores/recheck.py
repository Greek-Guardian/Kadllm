"""D1876 independent rescore. python3 recheck.py score_sealed (tokenizers required)."""
from pathlib import Path
import decimal, re, string, json, gzip, hashlib, sys
from collections import Counter
from tokenizers import Tokenizer

assert __debug__
root = Path(sys.argv[1])
raw = root/'fiber/quv64'
sha = lambda b: hashlib.sha256(b).hexdigest()
def read(name):
    p = root/name
    return gzip.open(p).read() if name.endswith('.gz') else p.read_bytes()
tok = Tokenizer.from_str(read('tokenizer.gz').decode())
data = json.loads(read('inputs.gz'))
record = dict(sha256={n:sha(read(n)) for n in ('tokenizer.gz','inputs.gz','test.jsonl','train.jsonl','dev-v1.1.json','q29/run.py','outputs.tgz')})
ref = [json.loads(l) for l in read('test.jsonl').splitlines()]
squad = {(p['context'], q['question']): [a['text'] for a in q['answers']] for a in json.loads(read('dev-v1.1.json'))['data'] for p in a['paragraphs'] for q in p['qas']}
def normalize(s):
    filtered=''.join(c for c in s.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(?:the|an|a)\b',' ',filtered).split())
def score(s,gold,task,strict):
    s = s.partition('\nQuestion:')[0].partition('\nPassage:')[0]
    # 标准四井及额外的保守检查，只接受单独一行完整数字
    if strict:
        m = re.search(r'(?m)^####[ \t]+([^\n]+)',s)
    else:
        m = re.search(r'####[ \t]*('+ (r'-?[0-9][0-9,]*(?:\.[0-9]+)?' if task=='gsm8k' else r'[^\n]+') +')',s)
    if not m: return 0,0
    answer=m[1].strip()
    if task=='gsm8k':
        if not re.fullmatch(r'-?\d[\d,]*(?:\.\d+)?',answer): return 0,0
        return 1,int(decimal.Decimal(answer.replace(',',''))==decimal.Decimal(gold))
    return 1,int(normalize(answer) in {normalize(x) for x in gold})

approved = json.loads((raw/'approved.json').read_text())
assert approved['count']==256
sets=[[],[],[]]
blind=[]
for task, rows in data.items():
    template=set()
    seen=set()
    candidates=[]
    for i,(key,q,gold,prompt,context) in enumerate(rows):
        if task=='gsm8k':
            assert not context and key==i and q==ref[key]['question']
            assert gold==ref[key]['answer'].split('#### ')[-1].strip().replace(',','')
        else: assert squad[context,q]==gold
        suffix=('Passage: '+context+'\n' if context else '')+'Question: '+q+'\nSolution:'
        assert prompt.endswith(suffix)
        header=prompt[:-len(suffix)]
        assert q not in header
        template.add(header)
        ids=tok.encode(prompt,add_special_tokens=False).ids
        h=sha((context or q).encode())
        if h in seen: continue
        seen.add(h)
        if len(ids)<=1152: candidates.append([task,i,h,ids])
    assert len(template)==1
    for group,part in zip(sets,[candidates[:4],candidates[4:20],candidates[64:320]]): group.extend(part)
    if task=='gsm8k':
        demo=re.findall(r'Question: (.*?)\nSolution:', header,re.S)
        train={json.loads(l)['question'] for l in read('train.jsonl').splitlines()}
        test={x['question'] for x in ref}
        assert len(demo)==len(set(demo)&train)==4 and not train&test
        record['gsm8k_demo_count_from_official_train']=len(demo)
    totals=Counter()
    for _,i,h,ids in candidates[64:320]:
        src=raw/f'{task}-{i}-1221.json'
        assert sha(src.read_bytes())==src.with_suffix('.sha').read_text()
        d=json.loads(src.read_bytes())
        assert (d['task'],d['i'],d['g'],d['prompt'],d['sig'],d['seed'])==(task,i,h,ids,approved['sig'],1221)
        assert [a['arm'] for a in d['results']]==['full','uv64']
        n=len(ids)
        assert len(d['logs'])==max(len(r['tokens']) for r in d['results'])
        for j,row in enumerate(d['logs']):
            t=n+j-1 if j else 0
            assert (row['j'],row['a'],row['b'],row['rollback'],row['add'],row['badd'])==(j,[t,t],t,[0,0],[1,1] if j else [n,n],1 if j else n)
        totals['steps']+=len(d['logs'])
        totals['paired']+=1
        totals['identical_tokens']+=d['results'][0]['tokens']==d['results'][1]['tokens']
        blind.append(dict(task=task,index=i,group=h,ids=ids,prompt=rows[i][3]))
        for r in d['results']:
            tokens=r['tokens']
            assert tok.decode(tokens,skip_special_tokens=False)==r['raw']
            text=tok.decode(tokens,skip_special_tokens=True)
            limit=256 if task=='gsm8k' else 160
            assert 0<len(tokens)<=limit
            end='limit'
            for j,v in enumerate(tokens,1):
                if v==151643: end='eos'
                elif j%8==0 and re.search(r'####[ \t]*[^\n]+\n|\nQuestion:',tok.decode(tokens[:j],skip_special_tokens=False)): end='boundary'
                if end!='limit':
                    assert j==len(tokens)
                    break
            assert end==r['finish'] and (end!='limit' or len(tokens)==limit)
            arm=r['arm']+'_'
            totals[arm+end]+=1
            parsed,correct=score(text,rows[i][2],task,False)
            assert parsed==bool(r['pred']) and correct==r['correct']
            totals[arm+'parsed']+=parsed
            totals[arm+'correct']+=correct
            totals[arm+'strict_line_correct']+=score(text,rows[i][2],task,True)[1]
    record[task]=dict(totals,official_rows=len(rows),template_sha=sha(header.encode()),eligible=len(candidates))
assert len(set(r[2] for g in sets for r in g))==552
assert set(raw.glob('*-1221.json'))=={raw/f'{t}-{i}-1221.json' for t,i,*_ in sets[0]+sets[2]}
protocol=[False,*sets,record['sha256']['q29/run.py'],'4b2a2765a61908bd51a71180e3bcf8839e59c90ddf947e26421cb17d1f2d670a']
assert sha(json.dumps(protocol).encode())==approved['sig'][:64]
record['signature']=approved['sig']
out=root/'prompts-blind.jsonl'
out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in blind))
record['sha256']['prompts-blind.jsonl']=sha(out.read_bytes())
print(json.dumps(record,indent=2,sort_keys=True))
