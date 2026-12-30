import torch,hashlib,random,json
from pathlib import Path
torch.set_num_threads(6)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('base.pt')=='7843ddf10e5b47c4521ba75856a9fed49bbfd9273ec6277c101f91d7a9bace42'
def load(p):return torch.load(p+'.pt',map_location='cpu',weights_only=True)
c=load('base');b=c['bridge'];w=b['linear.weight'];bias=b['linear.bias'].clone()
u,s,v=torch.linalg.svd(w.double(),full_matrices=False)
def part(idx):return (u[:,idx]*s[idx])@v[idx]
assert len(s)==2560
for r in (1536,2304,2368):
 old=load('r'+str(r))['bridge']
 assert torch.equal(old['linear.bias'],bias)
 err=(part(slice(0,r)).float()-old['linear.weight'].float()).norm()/w.norm()
 print(r,err.item(),flush=True)
 assert err<1e-5
lo=part(slice(0,1536))
lo=part(slice(0,2304))
meta={}
for i in range(8):
 idx=list(range(2368,2432)) if i==0 else sorted(random.Random(211000+i).sample(range(2368,2560),64))
 k='ax21alt'+str(i)
 b['linear.weight']=(lo+part(idx)).to(w.dtype)
 torch.save(c,k+'.pt');h=sha(k+'.pt');Path(k+'.sha').write_text(h+'\n')
 meta[k]=dict(sha=h,indices_one_based=[j+1 for j in idx],energy=float(s[idx].square().sum()/s.square().sum()),rank=2368)
Path('extra2110/meta.json').write_text(json.dumps(meta))
