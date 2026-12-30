from pathlib import Path
import hashlib
p=Path('fiber/generate.py')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='e73c2fdec5e7580f60100b977984bed4fec68e106032bc62942ba5529b1df21d'
s=p.read_text()
s=s[:s.index('basis=P(')]+"""assert not L
ck='q29/latest.pt'
assert common.sha(ck)==P('q29/latest.sha').read_text().strip()
d=common.load(ck)
assert d['step']==10000 and [g['weight_decay'] for g in d['optim']['param_groups']]==[.01,0.]
left,right,bias=[d['bridge'][k].float().cuda() for k in ('U','V','bias')]
assert left.shape[1]==right.shape[0]==64
sig+=common.sha(ck)+common.sha(p)
arms=['full','uv64']
"""+s[s.index('bs=len(arms)'):]
s=s[:s.index(' rng=torch.Generator')]+""" def bstep(x,offset,cache,kv=None):
  z=torch.cat([F.linear(x[:1],*wb),F.linear(F.linear(x[-1:],right),left,bias)])
"""+s[s.index('  o=B(inputs_embeds=z,use_cache=cache'):]
s=s.replace('for seed in (1221,1222,1223):item(r,seed)','item(r,1221)')
Path('q29/run.py').write_text(s)
