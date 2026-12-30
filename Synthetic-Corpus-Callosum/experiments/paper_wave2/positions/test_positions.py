import torch
from objective import backward
from select_pos import choose
torch.manual_seed(811)
head=torch.nn.Linear(11,101,bias=False).requires_grad_(False)
for n in (16,64,512):
    a=torch.randn(3,512,11,requires_grad=True)
    b=torch.randn_like(a)
    ix=torch.tensor([512*i+j for i in range(3) for j in range(n-i)])
    x=a.flatten(0,1)[ix]
    y=b.flatten(0,1)[ix]
    ref=torch.nn.functional.kl_div(head(x).log_softmax(-1),head(y).log_softmax(-1),reduction='batchmean',log_target=True)
    g=torch.autograd.grad(ref,a)[0]
    loss=backward(head,a,b,ix,1/len(ix),128)/len(ix)
    torch.testing.assert_close(g,a.grad,atol=1e-8,rtol=1e-5)
    torch.testing.assert_close(ref,loss)
    print(n,len(ix),float((g-a.grad).abs().max()))
v=list(range(512));s=v[::2]
assert set(choose('D',s,v,42))<=set(choose('E',s,v,42))
assert choose('A',s,v,42)==s[-16:]
assert choose('G',s,v,42)==v
