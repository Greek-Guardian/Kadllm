import json,sys,hashlib
d=json.load(open(sys.argv[1]))
assert hashlib.sha256(json.dumps(d['held'],sort_keys=True).encode()).hexdigest()=='5c701e78433eb1dd4d91e833ddfdbf8e8fae5923fd9521bcea7b3273f295bd37'
for phase in ('train','val'):
 sources={k:v for k,v in d['out'].items() if (k=='val')==(phase=='val')}
 print(phase,'rows',sum(v['rows'] for v in sources.values()))
 for t,label in [('gsm8k','q'),('gsm8k','q_masked'),('squad','q'),('squad','ctx')]:
  rows=[(n,l,i,k,r) for k,v in sources.items() for tt,ll,i,n,l,r,a,b in v['matches'] if tt==t and ll==label and i in d['held'][t]]
  print(t,label,'full',sorted(set(i for n,l,i,*_ in rows if l==n)),'peak',max((l for n,l,*_ in rows),default=0),'count >=8/12/20/50',[len(set(i for n,l,i,*_ in rows if l>=m)) for m in (8,12,20,50)])
