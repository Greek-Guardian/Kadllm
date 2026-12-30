"""Run from p28share, with read-only model assets."""
from pathlib import Path as P
import csv,re,decimal,json,string,hashlib,collections
from tokenizers import Tokenizer
T=Tokenizer.from_file('models/Qwen3.5-4B-Base/tokenizer.json')
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
assert sha('inputs.json')=='4b2a2765a61908bd51a71180e3bcf8839e59c90ddf947e26421cb17d1f2d670a'
data=json.load(open('inputs.json'))
archive={(task,g):list(map(int,s)) for task,g,*s in csv.reader(open('uv29/pairs.csv'))}
def norm(s):return [w for w in ''.join(v for v in s.lower() if v not in string.punctuation).split() if w not in ['a','an','the']]
def score(task,s,gold,legacy):
 text=s.partition('\nQuestion:')[0]
 if not legacy:text=text.partition('\nPassage:')[0]
 m=re.search(('####' if legacy else '#{3,}')+'[ \\t]*'+(r'(-?[0-9][0-9,]*(?:\.[0-9]+)?)' if task=='gsm8k' else r'([^\n]+)'),text)
 if m is None:return [0,0]
 hit=decimal.Decimal(m[1].replace(',',''))==decimal.Decimal(str(gold)) if task=='gsm8k' else norm(m[1]) in list(map(norm,gold))
 return [1,int(hit)]
for task in ['gsm8k','squad']:
 groups=set();order=[];sums=[0]*8;same=0
 for i,(k,q,g,s,c) in enumerate(data[task]):
  if (c or q) in groups:continue
  groups.add(c or q)
  ids=T.encode(s,add_special_tokens=False).ids
  if len(ids)<=1152:order.append((i,ids,g,hashlib.sha256((c or q).encode()).hexdigest()))
 for i,ids,g,dig in order[64:320]:
  path=P(f'fiber/uv64/{task}-{i}-1221.json')
  assert sha(path)==path.with_suffix('.sha').read_text()
  a=json.loads(path.read_text())
  assert a['g']==dig and a['prompt']==ids and a['i']==i and a['task']==task
  checks=[]
  x,y=a['results'];same+=x['tokens']==y['tokens']
  for row in [x,y]:
   assert T.decode(row['tokens'],skip_special_tokens=False)==row['raw']
   checks+=score(task,T.decode(row['tokens']),g,True)+score(task,row['raw'],g,False)
  assert checks==archive.pop((task,dig)),(task,i,checks)
  sums=[a+b for a,b in zip(sums,checks)]
 print(task,sums,'identical trajectories',same)
assert not archive
