import torch,hashlib,json,glob
from pathlib import Path
from safetensors.torch import save_file
p=Path('q29/latest.pt')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='7cfb0d2344a4a50359c742229e052fce8ed5fac119c9b85283db17f338c660d4'
d=torch.load(p,map_location='cpu',weights_only=True)
b=d['bridge']
assert set(b)=={'U','V','bias'}
save_file(b,'auditq64/q.safetensors')
for k,m in b.items():
 if m.ndim==2:print(k,torch.linalg.svdvals(m.double())[[0,-1]])
print('bias',b['bias'].norm())
for lane in range(8):
 with open(f'auditq64/{lane}.jsonl','x') as f:
  for name in sorted(glob.glob('fiber/quv64/*-1221.json'))[lane::8]:
   v=json.load(open(name))
   key=('pilot' if 'peak' in v['logs'][0] else '')+Path(name).stem
   print(json.dumps(dict(id=key,prompt=v['prompt'],limit=256 if v['task']=='gsm8k' else 160)),file=f)
