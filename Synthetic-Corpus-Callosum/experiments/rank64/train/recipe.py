import torch,numpy as np,math,json,hashlib,os,time
import torch.distributed as dist
from pathlib import Path
import ops as exp
SOURCES=("enwiki","zhwiki","news","zhweb","enweb","stories")
def raw(split):
    return [r for l in Path('long-relay-data.jsonl').read_text().splitlines() if (r := json.loads(l))['split'] == split]
LENGTH=512
GLOBAL=192
LOCAL=24
MICRO=8
TAIL=16
TOTAL=4096
WARMUP=128
PEAK=1e-4
FLOOR=1e-5
CYCLE=("zhwiki","zhweb","enwiki","enweb","zhwiki","zhweb","news","stories",
       "zhwiki","zhweb","enwiki","enweb","zhwiki","zhweb","news","enweb")


class Corpus:
    def __init__(self,root):
        self.data={s:np.load(root/f"{s}.npy",mmap_mode="r") for s in SOURCES}
        self.state={}
        assert all(x.ndim==2 and x.shape[1]==LENGTH for x in self.data.values())

    def positions(self,source,start,count):
        length=len(self.data[source])
        while count:
            epoch,position=divmod(start,length)
            key=(source,epoch)
            if source not in self.state or self.state[source][0]!=epoch:
                seed=4319+100003*epoch+SOURCES.index(source)
                self.state[source]=(epoch,np.random.default_rng(seed).permutation(length))
            take=min(count,length-position)
            yield from self.state[source][1][position:position+take]
            count-=take
            start+=take

    def indices(self,step,rank,global_batch):
        local=global_batch//8
        order=CYCLE*(global_batch//len(CYCLE))
        prior=order[:rank*local]
        shard=order[rank*local:(rank+1)*local]
        offsets={s:iter(self.positions(s,step*order.count(s)+prior.count(s),shard.count(s)))
                 for s in SOURCES}
        return [(s,next(offsets[s])) for s in shard]

    def batch(self,indices,device):
        ids=np.stack([self.data[s][i] for s,i in indices])
        return torch.from_numpy(ids).to(device=device,dtype=torch.long)


def lr_at(i,total=TOTAL):
    if i<WARMUP:
        return PEAK*(i+1)/WARMUP
    t=(i-WARMUP+1)/(total-WARMUP)
    return FLOOR+(PEAK-FLOOR)*(1+math.cos(math.pi*t))/2


def load(name,device):
    return AutoModelForCausalLM.from_pretrained(name,dtype=torch.bfloat16,
        attn_implementation="sdpa",device_map={"":device}).eval().requires_grad_(False)


def target_pair(a,b,ids):
    with torch.no_grad():
        h=exp.lower(a,ids,3)
        target=b(ids,use_cache=False,logits_to_keep=TAIL).logits.float()
    return h,target


def objective(a,b,bridge,ids):
    h,target=target_pair(a,b,ids)
    return exp.kl(exp.split_logits(b,bridge(h),3,TAIL),target)


@torch.no_grad()
def validation(a,b,m,rank,device,heldout):
    tot=torch.zeros((len(SOURCES),2),device=device,dtype=torch.float64)
    for j,s in enumerate(SOURCES):
        docs=[r for i,r in enumerate(heldout) if r["source"]==s and i%8==rank]
        if docs:
            ids=torch.tensor([r["ids"] for r in docs],device=device)
            total=0.
            for x in ids.split(MICRO):
                total+=objective(a,b,m,x).double()*len(x)
            tot[j,0]=total
            tot[j,1]=len(ids)
    dist.all_reduce(tot)
    assert bool((tot[:,1]>0).all())
    scores=(tot[:,0]/tot[:,1]).tolist()
    return dict(zip(SOURCES,scores))


def atomic_save(obj,path):
    temp=path.with_suffix(".tmp")
    torch.save(obj,temp)
    temp.replace(path)


def metadata(corpus_manifest):
    return dict(stages=["Qwen3-8B-Base:block3","Qwen3-4B-Base:block3"],width=1536,
                init="long-relay-w1536-0.0003.pt",length=LENGTH,global_batch=GLOBAL,
                microbatch=MICRO,world_size=8,steps=TOTAL,warmup=WARMUP,
                peak_lr=PEAK,final_lr=FLOOR,weight_decay_matrix=0.01,weight_decay_other=0.0,
                supervised_positions=TAIL,quota={s:GLOBAL//len(CYCLE)*CYCLE.count(s) for s in SOURCES},
                corpus_sha256=hashlib.sha256(corpus_manifest).hexdigest())


