"""仅在预测锁定后运行。参数为 sealed 目录及一个或多个独立输出 JSONL。"""
import sys, decimal, re, string, gzip, json, collections
from pathlib import Path
from tokenizers import Tokenizer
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

root=Path(sys.argv[1])
tok=Tokenizer.from_str(gzip.decompress((root/'tokenizer.gz').read_bytes()).decode())
data=json.loads(gzip.decompress((root/'inputs.gz').read_bytes()))
out=collections.Counter()
seen=set()
keys={f"{r['task']}-{r['index']}-1221" for r in map(json.loads,open(root/'prompts-blind.jsonl'))}
for f in sys.argv[2:]:
 for r in map(json.loads,open(f)):
  k=r['id']
  if k.startswith('pilot'):continue
  assert k in keys and k not in seen
  seen.add(k)
  task,i,_=k.split('-')
  text=tok.decode(r['tokens'],skip_special_tokens=True)
  ok,hit=score(text,data[task][int(i)][2],task,False)
  out[task]+=1;out[task+'_correct']+=hit;out[task+'_parsed']+=ok
print(json.dumps(out))
assert seen==keys and len(seen)==512
