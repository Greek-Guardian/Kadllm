from pathlib import Path
s=Path('run.py').read_text()
s=s[:s.index("  p=state")] + """  arm=state['arm']
  state['calls']+=1
  if arm in ('base','wrong','third'):
   state[arm]=(h.clone(),res.clone())
   return
  mode,src=arm.split('_')
  a,b=state[src]
  p=state['masks'][mode]
  x=(h[p]+res[p]).float()
  y=(a[p]+b[p]).float()
  state['norm']=(y-x).norm().item()
  h[p]=a[p]
  res[p]=b[p]
""" + s[s.index(" for j in (8,16,24)"):]
s=s[:s.index('    for arm,k')] + """    orig=enc(worlds[0][q])
    boundary=len(enc(worlds[0][q].rsplit('Question:',1)[0]))
    assert orig[:boundary]==enc(worlds[0][q].rsplit('Question:',1)[0])
    n=len(orig)
    changed=[j for j,(a,b) in enumerate(zip(orig,enc(worlds[1][q]))) if a!=b]
    assert max(changed)<boundary
    masks=dict(full=list(range(n)),pre=list(range(boundary)),post=list(range(boundary,n)),last=[n-1],pair=changed,rest=[j for j in range(boundary) if j not in changed],names=[pos],tail=[boundary-1])
    for arm,k in [('base',0),('wrong',1),('third',2),('full_base',0)]+[(m+'_'+src,0) for m in masks for src in ('wrong','third')]:
""" + s[s.index('     ids=enc'):]
s=s.replace('cfg=dict(depth','cfg=dict(masks=masks,depth').replace("      if cfg['arm']=='transfer':s['transfer']=s['wrong']\n      if cfg['arm']=='foil':s['foil']=s['third']","")
Path('pathrun.py').write_text(s)
