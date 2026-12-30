import torch, json, hashlib, numpy as np, transformers
from pathlib import Path as P
from transformers import AutoTokenizer
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
assert sha('best.pt')=='2a034348c1795d47c76741555cac6576665e7177a032efa674438fc3295ca8b0'
assert sha('long-relay-data.jsonl')=='68ca1dcede13440b455bdd195683f323adb21baafae3af8a2f2e394b3699531d'
assert sha('heavy-relay-corpus/READY.json')=='594237ab8ddea3b7f1cc7d65f32aa5606ba61350104378b1f53ff35b1182942f'
for s in json.load(open('heavy-relay-corpus/READY.json')):
 f='heavy-relay-corpus/'+s['source']+'.npy'
 assert sha(f)==s['window_sha256']
 x=np.load(f,mmap_mode='r')
 y=np.load('heavy-relay-linear-10000/teacher-'+s['source']+'.npy',mmap_mode='r')
 assert y.shape==(len(x),16,2560) and y.dtype==np.uint16
 print(s['source'],x.shape,y.shape)
a,b=[AutoTokenizer.from_pretrained('Qwen3-'+k+'B-Base') for k in '84']
assert a.get_vocab()==b.get_vocab() and a.all_special_ids==b.all_special_ids
print('tokenizer',[(t.bos_token_id,t.eos_token_id,t.all_special_ids) for t in (a,b)],torch.__version__,transformers.__version__)
d=torch.load('best.pt',weights_only=True,map_location='cpu')
assert d['step']==5824
w=d['bridge']['linear.weight'].double();bias=d['bridge']['linear.bias'].float()
u,s,v=torch.linalg.svd(w,full_matrices=False)
assert torch.allclose((u*s)@v,w,atol=1e-10)
for r in [64,16,32,128,256,512,1024,1536,2048]:
 left=(u[:,:r]*s[:r].sqrt()).float().contiguous()
 right=(s[:r,None].sqrt()*v[:r]).float().contiguous()
 err=(left.double()@right.double()-((u[:,:r]*s[:r])@v[:r])).norm()/w.norm()
 assert err<1e-6
 print('rank',r,err.item(),float(s[:r].square().sum()/s.square().sum()))
 f=P(f'init{r}.pt')
 if not f.exists():torch.save(dict(U=left,V=right,bias=bias),f)
 state=torch.load(f,weights_only=True,map_location='cpu')
 assert all(torch.equal(state[k],x) for k,x in zip(['U','V','bias'],[left,right,bias]))
