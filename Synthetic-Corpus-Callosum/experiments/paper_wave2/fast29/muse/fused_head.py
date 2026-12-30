"""保留非线性词头与 16 行 KL，合并词头矩阵乘。"""
import torch
from objective import values

def projected(head,x,y,idx,cap,chunk,denom,multiplier=None,width=64,back16=False):
    assert chunk==16 and width%chunk==0 and not head.weight.requires_grad and head.bias is None
    h=x.detach().flatten(0,1)
    t=y.detach().flatten(0,1)
    grad=torch.zeros_like(h)
    total=h.new_zeros((),dtype=torch.float32)
    def logdist(z):
        if multiplier is not None:z=z*multiplier
        if cap:z=cap*torch.tanh(z/cap)
        return z.float().log_softmax(-1)
    for j in idx.split(width):
        if len(j)<width:
            for u in j.split(chunk):
                a=h[u].requires_grad_()
                loss=values(head,a,t[u],cap,multiplier).sum()
                grad[u]=torch.autograd.grad(loss/denom,a)[0]
                total+=loss.detach()
            continue
        student=head(h[j]).detach()
        teacher=head(t[j]).detach()
        ds=[]
        for sf,tf in zip(student.split(chunk),teacher.split(chunk)):
            sf=sf.detach().requires_grad_()
            loss=torch.nn.functional.kl_div(logdist(sf),logdist(tf),reduction='none',log_target=True).sum(-1).sum()
            ds.append(torch.autograd.grad(loss/denom,sf)[0])
            total+=loss.detach()
        if back16:
            for u,d in zip(j.split(chunk),ds):grad[u]=d@head.weight
        else:
            grad[j]=torch.cat(ds)@head.weight
    x.backward(grad.view_as(x))
    return total
