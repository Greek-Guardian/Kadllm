"""Export all frozen affine paths from the same joint training checkpoint."""
from pathlib import Path
from itertools import permutations
import hashlib,torch,sys,json
f=Path(sys.argv[1])
sha=hashlib.sha256(f.read_bytes()).hexdigest()
c=torch.load(f,map_location='cpu',weights_only=True)
g=c['config'];held=g['held']
assert held not in g['edges'] and len(set(g['edges']))==5
out=f.parent/('export-'+sha[:12]);out.mkdir(exist_ok=True)
manifest={}
for a,b in permutations(g['cuts'],2):
 e,d=c['enc'][a+'.weight'].double(),c['dec'][b+'.weight'].double()
 mu,b0=c['centers'][a].double(),c['dec'][b+'.bias'].double()
 w=d@e
 bias=b0-w@mu
 x=torch.randn(64,w.shape[1],dtype=torch.double,generator=torch.Generator().manual_seed(1402))
 err=((x-mu)@e.T@d.T+b0-(x@w.T+bias)).abs().max().item()
 assert err<1e-7
 path=out/(a+b+'.pt')
 obj=dict(step=c['step'],source_sha=sha,config=dict(cuts=[g['cuts'][a],g['cuts'][b]],held=held,edge=a+b),bridge={'linear.weight':w.float(),'linear.bias':bias.float()})
 torch.save(obj,path)
 manifest[a+b]=dict(heldout=a+b==held,max_error=err,sha=hashlib.sha256(path.read_bytes()).hexdigest())
(out/'manifest.json').write_text(json.dumps(dict(source_sha=sha,paths=manifest),indent=2))
