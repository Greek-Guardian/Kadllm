from pathlib import Path
from itertools import permutations
import torch,json,hashlib
root=Path('exports/grpo512')
out=Path('wave2/paths')
out.mkdir(exist_ok=True)
sources=json.loads((root/'READY.json').read_text())['sha256']
cuts=dict(L=17,Q=17,S=19)
edges={}
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for a,b in permutations(cuts,2):
 f=root/(a+b+'.pt')
 assert sha(f)==sources[f.name]
 c=torch.load(f,weights_only=True,map_location='cpu')
 assert c['step']==512 and list(c['config']['cuts'])==[cuts[a],cuts[b]]
 edges[a+b]=[c['bridge'][k].double().cuda() for k in ('weight','bias')]
torch.manual_seed(1402)
manifest={}
for a,b,d in permutations(cuts):
 for path in (a+b,a+d+b,a+b+a,a+b+d+a):
  w,bias=edges[path[:2]]
  x=torch.randn(64,w.shape[1],device='cuda',dtype=torch.float64)
  y=x
  for i in range(len(path)-1):
   m,v=edges[path[i:i+2]]
   y=y@m.T+v
   if i:w,bias=m@w,m@bias+v
  error=(x@w.T+bias-y).abs().max().item()
  assert error<1e-7
  f=out/(path+'.pt')
  state={'linear.weight':w.float().cpu(),'linear.bias':bias.float().cpu()}
  cfg={'cuts':[cuts[path[0]],cuts[path[-1]]],'path':path}
  torch.save(dict(config=cfg,step=512,bridge=state),f)
  manifest[path]=dict(sha=sha(f),maxerr=error,shape=list(w.shape),bias_norm=bias.norm().item())
  print(path,error,flush=True)
assert len(manifest)==24
(out/'manifest.json').write_text(json.dumps(dict(sources=sources,paths=manifest),indent=2))
