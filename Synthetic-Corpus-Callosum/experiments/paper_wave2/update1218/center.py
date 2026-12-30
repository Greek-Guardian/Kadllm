import torch,hashlib
from pathlib import Path
def get(k):
 return torch.load(k+'.pt',map_location='cpu',weights_only=True)
assert hashlib.sha256(Path('train.jsonl').read_bytes()).hexdigest()=='9d7947caf214f5f74f0091881fa0fbb76a48baba36d9ed5068cfe8d6d3822549'
mu=torch.zeros(3072,dtype=torch.double)
for j in range(0,2048,16):
 x,y=get(f'cachefit/{j:04}')
 assert x.shape==(16,64,3072)
 mu+=x.double().mean((0,1))/128
c=get('grpo')
w='linear.weight';b='linear.bias'
W=c['bridge'][w].double()
B=c['bridge'][b].double()
U,S,V=torch.linalg.svd(W,full_matrices=False)
flat=((U@V)*S.square().mean().sqrt()).float()
for k,m in [('u18c1024',get('u18r1024')['bridge'][w]),('u18c1536',get('u18r1536')['bridge'][w]),('u18flat',flat),('u18flatc',flat)]:
 a=c['bridge']
 a[w]=m
 a[b]=(B if k=='u18flat' else B+(W-m.double())@mu).float()
 assert torch.isfinite(a[b]).all()
 with open(k+'.pt','xb') as f:torch.save(c,f)
 assert torch.equal(get(k)['bridge'][w],m)
 print(k,hashlib.sha256(Path(k+'.pt').read_bytes()).hexdigest())
