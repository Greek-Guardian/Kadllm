"""CounterFact 主体末位置交换。所有层号为完整块数。"""
from pathlib import Path
import json, random, hashlib, sys, collections
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText

P=Path
facts=json.load(open('facts.json'))
assert hashlib.sha256(P('facts.json').read_bytes()).hexdigest()=='c8a4e6939978066019445035d64a28caae82976c305d46f230f7b7d6975f299d'
names=['Llama-3.2-3B','Qwen3.5-4B-Base']
paths=[P('../models')/n for n in names]
def encode(path):
    tok=AutoTokenizer.from_pretrained(path)
    data={}
    for i,r in enumerate(facts):
        if r['split']=='demo':continue
        left,right=r['template'].split('{}')
        prefix=left+r['subject']
        prompt=prefix+right
        x=tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
        y=tok.encode(prompt+' '+r['answer'],add_special_tokens=False)
        pos=[j for j,(_,end) in enumerate(x.offset_mapping) if end==len(prefix)]
        if len(pos)==1 and 0<pos[0]<len(x.input_ids)-1 and y[:-1]==x.input_ids:
            data[i]=(x.input_ids,pos[0],y[-1])
    return data

def load(m):
    cls=[AutoModelForCausalLM,AutoModelForImageTextToText][m]
    model=cls.from_pretrained(paths[m],dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
    return model,(model.model if not m else model.model.language_model).layers[[13,7][m]]

def batches(data,indices):
    sizes=collections.defaultdict(list)
    for i in indices:sizes[len(data[i][0])].append(i)
    for group in sizes.values():
        for start in range(0,len(group),32):
            yield group[start:start+32]

def forward(model,block,data,idx,patch=None):
    ids=torch.tensor([data[i][0] for i in idx],device='cuda')
    pos=torch.tensor([data[i][1] for i in idx],device='cuda')
    row=torch.arange(len(idx),device='cuda')
    saved=[]
    def hook(mod,args,out):
        h=out[0] if isinstance(out,tuple) else out
        if patch is None:saved.append(h[row,pos].float().cpu())
        else:h[row,pos]=patch.to(h)
    handle=block.register_forward_hook(hook)
    try: logits=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    finally:handle.remove()
    return logits,saved

@torch.inference_mode()
def main():
    shard=int(sys.argv[1])
    a,b=map(encode,paths)
    common=sorted(a.keys() & b.keys())
    if shard>=0:
        m=shard%2
        model,block=load(m)
        data=[a,b][m]
        cache={}
        for idx in batches(data,common[shard//2::4]):
            scores,h=forward(model,block,data,idx)
            for i,p,x in zip(idx,scores.argmax(-1).tolist(),h[0]):
                cache[i]=(p,x.clone())
        torch.save(cache,f'keys{shard}.pt')
        print('extracted',shard,len(cache),flush=True)
        return
    A,B=[{i:v for j in range(m,8,2) for i,v in torch.load(f'keys{j}.pt',weights_only=True).items()} for m in (0,1)]
    assert len(A)==len(B)==len(common)
    known=[i for i in common if A[i][0]==a[i][2] and B[i][0]==b[i][2]]
    train=[i for i in known if facts[i]['split']=='train']
    test=[i for i in known if facts[i]['split']=='test']
    assert not {facts[i]['subject'] for i in train}&{facts[i]['subject'] for i in test}
    rng=random.Random(920)
    pairs={}
    for i in test:
        pool=[j for j in test if facts[i]['rel']==facts[j]['rel'] and facts[i]['subject']!=facts[j]['subject'] and b[i][2]!=b[j][2]]
        if not pool:continue
        j=rng.choice(pool)
        wrong=[k for k in pool if facts[k]['subject']!=facts[j]['subject'] and b[k][2]!=b[j][2]]
        pairs[i]=(j,rng.choice(wrong) if wrong else None)
    print('eligible, train, test, paired',len(common),len(train),len(test),len(pairs),flush=True)
    assert pairs and train
    def mat(cache,idx):return torch.stack([cache[i][1] for i in idx]).cuda()
    X,Y=mat(A,train),mat(B,train)
    u,v=X.mean(0),Y.mean(0)
    X-=u; Y-=v
    L,sigma,R=torch.linalg.svd(X.double().T@Y.double(),full_matrices=False)
    rotation=(L@R).float()
    keep=sigma>sigma.max()*1e-10
    supported=(L[:,keep]@R[keep]).float()
    scale=Y.norm()/X.norm()
    weights={}
    for tag,path,sha in [('KL','../d14-r8-kl.pt','10fb063d645757827a858532ceaabf3f07651d8d039e6d08670c3a1dd8ce9dab'),('GRPO','../d14-r8.pt','78e9a69c36f1c68da12692b41e49ec3ee1a662acc8663c9afe9f8946aabba2b0')]:
        assert hashlib.sha256(P(path).read_bytes()).hexdigest()==sha
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert tuple(ck['config']['cuts'])==(13,7) and list(ck['config']['models'])==names
        weights[tag]=[ck['bridge']['linear.'+k].float().cuda() for k in ('weight','bias')]
    model,block=load(1)
    records=[]
    for I in batches({i:b[j] for i,(j,_) in pairs.items()},pairs):
        J=[pairs[i][0] for i in I]
        K=[i if pairs[i][1] is None else pairs[i][1] for i in I]
        x=mat(A,I)
        modes={'native':None,'identity':mat(B,J),'supported':(x-u)@supported*scale+v,'self':mat(B,I),'rotation':(x-u)@rotation*scale+v}
        for tag,(w,bias) in weights.items():
            modes[tag]=x@w.T+bias
            modes[tag+'_wrong']=mat(A,K)@w.T+bias
            modes[tag+'_no_bias']=x@w.T
            modes[tag+'_same']=mat(A,J)@w.T+bias
        for mode,z in modes.items():
            scores,_=forward(model,block,b,J,z)
            for i,j,k,p,s in zip(I,J,K,scores.argmax(-1).tolist(),scores):
                if mode.endswith('_wrong') and pairs[i][1] is None:continue
                gold,old=b[i][2],b[j][2]
                if mode in ('identity','native'):assert p==old
                records.append(dict(i=i,j=j,wrong=pairs[i][1],mode=mode,hit=int(p==gold),retain=int(p==old),pred=p,margin=float(s[gold]-s[old]),rel=facts[i]['rel']))
    P('rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    result={m:[sum(r['hit'] for r in records if r['mode']==m),sum(r['mode']==m for r in records)] for m in modes}
    print(result,flush=True)
    P('summary.json').write_text(json.dumps(dict(supported_rank=int(keep.sum()),eligible=len(common),train=len(train),test=len(test),hits=result)))
if __name__=='__main__':main()

