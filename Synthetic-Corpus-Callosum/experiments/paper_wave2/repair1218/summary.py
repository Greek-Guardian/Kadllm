import json,glob,os,time,collections
from pathlib import Path
counts=dict(squad=480,arc=1172,wino=1267,hella=10042,lambada=5153,math500=500,gsm8k=1319,svamp=1000,articles=120,free=16)
def summarize(d):
 a=collections.defaultdict(dict)
 for f in d.glob('*-relay-*.jsonl'):
  for l in f.open():
   if not l.endswith('\n'):break
   x=json.loads(l);t=x['task'];assert x['index'] not in a[t]
   a[t][x['index']]=x
 out={}
 for t,r in a.items():
  v=list(r.values())
  q=out[t]=dict(n=len(r),expected=counts[t],sha=v[0]['sha'])
  assert all(x['sha']==q['sha'] for x in v)
  if 'correct' in v[0]:
   q.update(correct=sum(x['correct'] for x in v),parsed=sum(x['pred'] is not None for x in v))
  if t=='squad':q.update(f1=sum(x['f1'] for x in v)/len(v))
  if 'tokens' in v[0]:q.update(limit=sum(x['stop']=='limit' or x['stop']=='length' for x in v))
  if t in ('free','articles'):
   def rep(tok):
    grams=list(zip(tok,tok[1:],tok[2:],tok[3:]))
    return 1-len(set(grams))/len(grams) if grams else 0
   q.update(mean_rep4=sum(rep(x['tokens']) for x in v)/len(v))
 if (d/'verified').exists():
  assert all(set(a[t])==set(range(32,512) if t=='squad' else range(n)) for t,n in counts.items())
  def acc(t):return out[t]['correct']/counts[t]
  out['pass']=acc('arc')>.25 and acc('hella')>.25 and acc('wino')>.5 and acc('lambada')>0 and acc('squad')>=.20 and out['squad']['parsed']>=384 and any(acc(t)>=.10 and out[t]['parsed']/counts[t]>=.5 for t in ('gsm8k','svamp'))
 return out
while True:
 s={d.name:summarize(d) for d in Path('.').glob('fix18??') if d.is_dir()}
 f=Path('repair1218/status.tmp');f.write_text(json.dumps(s,indent=2));f.replace('repair1218/status.json')
 if len(s)==6 and all('pass' in x for x in s.values()):break
 time.sleep(120)
