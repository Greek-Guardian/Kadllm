from pathlib import Path
import json,statistics
for s in (12181,12182):
 for a in ('intact','fresh','outer','latent'):
  p=Path(f'{a}ih{s}/events.jsonl')
  if not p.exists():continue
  r={x['step']:x['kl']['LS'] for x in map(json.loads,p.read_text().splitlines()) if x['event']=='step'}
  if r:print(s,a,max(r),[round(statistics.mean(r[i] for i in range(t-24,t+1,8)),4) for t in (32,128,256,512,1024) if max(r)>=t])
