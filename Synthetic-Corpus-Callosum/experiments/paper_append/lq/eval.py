import os,time,sys,json
from pathlib import Path
from scoring import *
def main():
    from vllm import LLM,SamplingParams
    from transformers import AutoTokenizer
    key,rank,parts,tp=sys.argv[1:]
    tp=int(tp)
    path=Path(os.environ['OUT'])/f'{key}-relay-{rank}.jsonl'
    seen={(r['task'],r['index']) for r in map(json.loads,open(path))} if path.exists() else set()
    from relay import engine as build
    import hashlib
    llm,tok=build(key)
    sha=hashlib.sha256(Path(key+'.pt').read_bytes()).hexdigest() if Path(key+'.pt').exists() else hashlib.sha256(Path('models/'+('Llama-3.2-3B' if key=='llama' else 'Qwen3.5-4B-Base')+'/config.json').read_bytes()).hexdigest()
    data=json.load(open('inputs.json'))
    data['free']=[{k:v for k,v in r.items() if k in ['id','prompt','temp','lang','length','type','records']} for r in map(json.loads,open('source16.jsonl'))]
    assert len(data['free'])==16
    def gen(ids,limit,**kw):
        assert max(map(len,ids))+limit<=8192
        return llm.generate([dict(prompt_token_ids=q) for q in ids],SamplingParams(temperature=0.,max_tokens=limit,ignore_eos=kw.pop('ignore_eos',False),allowed_token_ids=None,detokenize=False,**kw),use_tqdm=False)
    with path.open('a',buffering=1) as f:
        for task in ['squad','gsm8k','svamp','math500','articles','free','arc','lambada','wino','hella']:
            pending=[(n,r) for n,r in enumerate(data[task]) if n%int(parts)==int(rank) and (task,n) not in seen]
            if os.getenv('PILOT'):pending=pending[:int(os.environ['PILOT'])]
            print(time.time(),task,len(pending),flush=True)
            def save(n,**kw):
                print(json.dumps(dict(task=task,index=n,arm=key,backend='vllm-0.18.0',tp=tp,sha=sha,**kw),ensure_ascii=False),file=f)
            for start in range(0,len(pending),32):
                rows=pending[start:start+32]
                if task=='free':
                    for n,row in rows:
                        ids=tok.encode(row['prompt'],add_special_tokens=False)
                        assert len(ids)+1024<=8192
                        y=llm.generate([dict(prompt_token_ids=ids)],SamplingParams(temperature=row['temp'],seed=811,max_tokens=1024,detokenize=False),use_tqdm=False)[0].outputs[0]
                        save(n,**row,output=tok.decode(y.token_ids),tokens=list(y.token_ids),stop=y.finish_reason)
                    continue
                if task in ('arc','hella','wino','lambada'):
                    batch=[(n,*encode(tok,c,t),len(t.strip())) for n,(opts,gold) in rows for c,t in opts]
                    scores={n:[] for n,_ in rows}
                    for (n,ids,i,length),out in zip(batch,gen([z[1] for z in batch],1,prompt_logprobs=1),strict=True):
                        probs=[out.prompt_logprobs[j][ids[j]] for j in range(i,len(ids))]
                        score=sum(p.logprob for p in probs)
                        if task in ('arc','hella'):score/=length
                        scores[n].append((score,all(p.rank==1 for p in probs)))
                    for n,(opts,gold) in rows:
                        s=scores[n];pred=max(range(len(s)),key=lambda j:s[j][0])
                        save(n,scores=s,gold=gold,pred=pred,correct=s[-1][1] if task=='lambada' else pred==gold)
                    continue
                ids=[tok.encode(row['prompt'] if task=='articles' else row[3],add_special_tokens=False) for n,row in rows]
                limit=dict(squad=160,math500=512).get(task,256)
                for (n,row),r in zip(rows,gen(ids,limit),strict=True):
                    out=[];stop='eos' if r.outputs[0].finish_reason=='stop' else 'limit'
                    if task=='articles':
                        out=list(r.outputs[0].token_ids)
                        save(n,**row,output=tok.decode(out),tokens=out,stop=stop)
                        continue
                    orig,question,gold,_,_=row
                    pat=ANSWER if task in ('squad','math500') else NUMBER
                    for token in r.outputs[0].token_ids:
                        if token==tok.eos_token_id:
                            stop='eos';break
                        out.append(token)
                        if len(out)%8==0:
                            txt=tok.decode(out);_,m=trim(txt,pat)
                            if NEXT.search(txt) or (m and '\n' in txt[m.end():]):
                                stop='answer' if m else 'next_question';break
                    text,m=trim(tok.decode(out),pat)
                    pred=m.group(1).strip() if m else None
                    extra={}
                    if task in ('squad','math500'):
                        pred=complete_answer(task,text,pred)
                        if task=='squad':ok,extra['f1']=squad_score(gold,pred)
                        else:ok=grade_math(gold,pred)
                    else:ok=pred is not None and Decimal(pred.replace(',',''))==Decimal(gold)
                    save(n,raw=tok.decode(r.outputs[0].token_ids),tokens=list(r.outputs[0].token_ids),finish=r.outputs[0].finish_reason,orig=orig,question=question,gold=gold,pred=pred,correct=ok,output=text,stop=stop,**extra)
if __name__=='__main__':main()
