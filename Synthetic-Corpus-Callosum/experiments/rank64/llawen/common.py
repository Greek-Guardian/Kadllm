import os,sys,json,hashlib,torch
from pathlib import Path as P
torch.set_num_threads(3)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def save(x,p):
 f=P(p+'.tmp')
 torch.save(x,f);f.replace(p)
def check():
 assert sha('d14-r8.pt')=='78e9a69c36f1c68da12692b41e49ec3ee1a662acc8663c9afe9f8946aabba2b0'
 assert sha('spectral0800/lr24-14b/cov.pt')=='fc215807772a7a03ecf03122f57643fb6c5323eb2dc4c94cf519412213c20af6'
 assert sha('spectral0800/factors.pt')=='f840c6b5ea46a7019ad05cbcbb43023367243b18fd840c57deb8de7227771b93'
 assert sha('facts.json')=='c8a4e6939978066019445035d64a28caae82976c305d46f230f7b7d6975f299d'
 assert sha('key.py')=='934129ad62f14297ea46dddd31fbe944de4389d6a5fedf0070832ddcce7d57ff'
 assert sha('tasks.py')=='2dd6c443261bcf58c4097a4aa5e4d775de03d84116971c4c0b53678140d2dda1'
 assert sha('inputs.json')=='4b2a2765a61908bd51a71180e3bcf8839e59c90ddf947e26421cb17d1f2d670a'
def wb():
 d=load('d14-r8.pt')['bridge']
 return d['linear.weight'].double(),d['linear.bias'].double()
def fact():
 a=json.load(open('facts.json'))
 A,B=[{i:h for j in range(m,8,2) for i,h in load(f'pkgrid0730/cache{j}.pt').items()} for m in (0,1)]
 tr=[i for i in sorted(A) if a[i]['split']=='train']
 pairs=load('spectral0800/rl14.pt')['pairs']
 assert len(tr)==1189 and len(pairs)==363
 assert not {a[i]['subject'] for i in tr}&{a[i]['subject'] for p in pairs for i in p[:3]}
 X,Y=[torch.stack([C[i][d] for i in tr]).double() for C,d in [(A,1),(B,0)]]
 T=torch.stack([A[i][1] for col in [0,2] for i in [p[col] for p in pairs]]).double()
 return X,Y,pairs,T
def shared(X,Y):
 d=load('spectral0800/factors.pt')
 L,s,_=torch.linalg.svd((X-X.mean(0)).T@(Y-Y.mean(0)),full_matrices=False)
 assert s[511]>1e-10*s[0]
 V=d['V']
 def bis(A,B):
  m,c,n=torch.linalg.svd(A.T@B)
  return torch.nn.functional.normalize(A@m+B@n.T,dim=0),c
 h,c=bis(V[:256].T,L[:,:256])
 def rem(q):return torch.linalg.qr(q-h@(h.T@q))[0]
 g,_=bis(rem(V[256:512].T),rem(L[:,256:512]))
 H=torch.cat([h,g],1)
 assert (H.T@H-torch.eye(512)).abs().max()<1e-7
 return H,c
