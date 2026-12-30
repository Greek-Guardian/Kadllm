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
groups={'target':list(range(2304,2368)),'left':list(range(2240,2304)),'right':list(range(2368,2432))}
for i in range(8):groups['rand'+str(i)]=sorted(random.Random(210200+i).sample(list(range(1536,2304))+list(range(2368,2560)),64))
for i in range(5):groups['near'+str(i)]=sorted(random.Random(210300+i).sample(list(range(2176,2304))+list(range(2368,2496)),64))
meta={}
for name,idx in groups.items():
 t=part(idx)
 for op,z in [('drop',w.double()-t),('add',lo+t)]:
  k='ax21'+op+name
  b['linear.weight']=z.to(w.dtype)
  assert torch.equal(b['linear.bias'],bias)
  torch.save(c,k+'.pt');h=sha(k+'.pt');Path(k+'.sha').write_text(h+'\n')
  meta[k]=dict(sha=h,indices_one_based=[j+1 for j in idx],energy=float(s[idx].square().sum()/s.square().sum()),rank=2496 if op=='drop' else 1600)
Path('axis2102/meta.json').write_text(json.dumps(meta))
print(len(meta),meta['ax21addtarget']['energy'])
