from models import load
import torch,json
from data import *
m,h=load('L','cpu')
m.layers=m.layers[18:];m.config.num_hidden_layers=len(m.layers)
for j,l in enumerate(m.layers):l.self_attn.layer_idx=j
m.cuda();h.cuda()
out=[]
for ids,x in torch.load('dev.pt',map_location='cpu',weights_only=True):
 z=m(inputs_embeds=x.bfloat16().cuda()[None],use_cache=False).last_hidden_state[0,-1]
 out.append(torch.nn.functional.linear(z.float(),h.weight.float()).log_softmax(-1).cpu())
torch.save(out,'reference.pt')
