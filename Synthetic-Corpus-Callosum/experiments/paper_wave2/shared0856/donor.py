import torch,os,sys
from data import *
from models import alignment,load,truncate,aligned
from multiprocessing.connection import Listener
al=alignment('Q','L')
torch.set_num_threads(1)
d,head=load('Q','cpu');truncate(d,18);del head;d.cuda()
p=torch.load('ql0856/bridge.pt',weights_only=True,map_location='cuda')
@torch.inference_mode()
def project(ids):
 global data,context
 if len(ids)>1:
  context=ids[:]
  data=b''.join(al.bbytes[i] for i in ids)
  x=aligned(d,[al.plan(ids)],'Q')[0]
  ref=d(input_ids=torch.tensor([al.encode_prefix(data)],device='cuda'),use_cache=False).last_hidden_state[0,-1]
  assert torch.cosine_similarity(ref.float(),x[-1].float(),dim=0)>.998
 else:
  context+=ids
  data+=al.bbytes[ids[0]]
  from prefix import lossless
  x=d(input_ids=torch.tensor([lossless(al,data)],device='cuda'),use_cache=False).last_hidden_state[0,-1:]
 return torch.nn.functional.linear(x.float(),p['weight'],p['bias']).cpu()
if sys.argv[1]=='dev':
 rows=[]
 for i in range(8):
  ids=al.b.encode(prompt(i),add_special_tokens=False)
  rows.append((ids,project(ids)))
 torch.save(rows,'dev.pt')
else:
 path=os.environ['SOCK'];Path(path).unlink(missing_ok=True)
 with Listener(path,family='AF_UNIX',backlog=4) as srv:
  a=srv.accept();b=srv.accept()
  while True:
   try:x=a.recv();y=b.recv()
   except EOFError:break
   assert x==y
   out=project(x).numpy().tobytes()
   a.send_bytes(out);b.send_bytes(out)
