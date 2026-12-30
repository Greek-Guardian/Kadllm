import torch

def values(head,x,y,cap,multiplier=None):
    def dist(h):
        z=head(h)
        if multiplier is not None:z=z*multiplier
        if cap:z=cap*torch.tanh(z/cap)
        return z.float().log_softmax(-1)
    p=dist(y.detach())
    return torch.nn.functional.kl_div(dist(x),p,reduction='none',log_target=True).sum(-1)

def chunked(head,x,y,idx,cap,chunk,denom,multiplier=None):
    assert chunk>0 and x.shape==y.shape and denom>0
    h=x.detach().flatten(0,1)
    target=y.detach().flatten(0,1)
    grad=torch.zeros_like(h)
    total=h.new_zeros((),dtype=torch.float32)
    for j in idx.split(chunk):
        a=h[j].requires_grad_()
        loss=values(head,a,target[j],cap,multiplier).sum()
        grad[j]=torch.autograd.grad(loss/denom,a)[0]
        total+=loss.detach()
    x.backward(grad.view_as(x))
    return total
