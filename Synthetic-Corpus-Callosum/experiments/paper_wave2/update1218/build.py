import torch,random,json,hashlib,string
from pathlib import Path
d=Path('update1218')
assert hashlib.sha256(Path('grpo.pt').read_bytes()).hexdigest()=='78e9a69c36f1c68da12692b41e49ec3ee1a662acc8663c9afe9f8946aabba2b0'
prefix=json.loads(next(open('bind1738/input.jsonl')))['prompt'].rsplit('\n\n',1)[0]+'\n\n'
n=0
with open(d/'input.jsonl','x') as f:
 for seed in [121801,121802]:
  rng=random.Random(seed)
  for family in range(256):
   q,u,v,h=rng.sample('wxyz',4)
   side=rng.randrange(2)
   for kind,abc in [('digit',string.digits),('letter',string.ascii_lowercase)]:
    a={}
    for k in 'wxyz':
     while True:
      s=''.join(rng.choices(abc,k=3))
      if s not in a.values():break
     a[k]=s
    for order in [0,1]:
     lines=[f'{k} = {((s,k) if order==0 else (k,s))}' for k,s in a.items()]
     for task,pair in [('read',None),('hit',[q,u]),('other',[v,u])]:
      extra=[]
      if pair:
       i,j=pair[::-1] if side else pair
       extra=[f'{i}, {j} = {j}, {i}']
      b=a.copy()
      if pair:b[i],b[j]=b[j],b[i]
      prompt=prefix+'\n'.join(lines+extra+[f'print({q}[{order}])','Output:'])
      print(json.dumps(dict(index=n,family=family,seed=seed,kind=kind,order=order,task=task,old=a[q],new=a[u],gold=b[q],prompt=prompt)),file=f)
      n+=1
assert n==6144
c=torch.load('grpo.pt',map_location='cpu',weights_only=True)
w=c['bridge']['linear.weight']
U,S,V=torch.linalg.svd(w.double(),full_matrices=False)
for r in [1024,1536]:
 c['bridge']['linear.weight']=((U[:,:r]*S[:r])@V[:r]).to(w.dtype)
 torch.save(c,f'u18r{r}.pt')
