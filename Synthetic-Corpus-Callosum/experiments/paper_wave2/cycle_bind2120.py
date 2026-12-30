import sys,json,hashlib
from pathlib import Path
def main():
 from relay import engine
 from vllm import SamplingParams
 k=sys.argv[1]
 llm,t=engine(k)
 rows=list(map(json.loads,open('bind2120/test.jsonl')))
 path=Path('bind2120/'+k+'.jsonl')
 assert len(rows)==11264
 sha=hashlib.sha256(Path(k+'.pt').read_bytes()).hexdigest() if Path(k+'.pt').exists() else 'native'
 seen=sum(1 for _ in path.open()) if path.exists() else 0
 with path.open('a',buffering=1) as f:
  for i in range(seen,len(rows),64):
   pairs=[]
   for r in rows[i:i+64]:
    p='Answer using only the passage. Write only the value.\n\nPassage: '+r['context']+'\nQuestion: '+r['question']+'\nAnswer:'
    x=t.encode(p,add_special_tokens=False)
    for label in ['answer','foil']:
     ids=t.encode(p+' '+r[label],add_special_tokens=False)
     assert ids[:len(x)]==x and len(ids)>len(x)
     pairs.append((ids,len(x)))
   out=llm.generate([dict(prompt_token_ids=x) for x,_ in pairs],SamplingParams(temperature=0,max_tokens=1,prompt_logprobs=1,detokenize=False),use_tqdm=False)
   v=[sum(y.prompt_logprobs[j][x[j]].logprob for j in range(n,len(x))) for (x,n),y in zip(pairs,out,strict=True)]
   for j in range(0,len(v),2):
    print(json.dumps(dict(index=i+j//2,sha=sha,lp=v[j],foil=v[j+1],margin=v[j]-v[j+1],nt=[len(x)-n for x,n in pairs[j:j+2]])),file=f)
 assert [r['index'] for r in map(json.loads,path.open())]==list(range(len(rows)))
 path.with_suffix('.done').touch()
if __name__=='__main__':main()
