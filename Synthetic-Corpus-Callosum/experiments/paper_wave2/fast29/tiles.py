"""固定运算形状，按原始块顺序计算 KL；同一进程内禁止并发改变 matmul 设置。"""
import torch
from objective import values

class HeadGraph:
 def __init__(self,head,z,cap,chunk=16,group=8):
  self.chunk=chunk;self.size=chunk*group
  self.a,self.b=[z.new_empty((self.size,z.shape[-1])).zero_() for _ in range(2)]
  self.n=torch.ones((),device=z.device,dtype=torch.long)
  self.base=z.new_zeros((),dtype=torch.float)
  def run():
   grad=torch.empty_like(self.a)
   total=self.base.clone()
   for i in range(0,self.size,chunk):
    a=self.a[i:i+chunk].detach().requires_grad_()
    loss=values(head,a,self.b[i:i+chunk],cap).sum()
    grad[i:i+chunk]=torch.autograd.grad(loss/self.n,a)[0]
    total+=loss.detach()
   return total,grad
  stream=torch.cuda.Stream()
  stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(2):run()
  torch.cuda.current_stream().wait_stream(stream)
  self.graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(self.graph,stream=stream):
   self.total,self.grad=run()
  self.head=head;self.cap=cap
 def compute(self,z,y,idx,n):
  h=z.detach().flatten(0,1);t=y.detach().flatten(0,1)
  grad=torch.zeros_like(h);loss=h.new_zeros((),dtype=torch.float)
  self.n.copy_(n)
  for j in idx.split(self.size):
   k=j.numel()//self.chunk*self.chunk
   if k==self.size:
    self.a.copy_(h[j]);self.b.copy_(t[j]);self.base.copy_(loss)
    self.graph.replay();grad[j]=self.grad;loss.copy_(self.total)
   else:
    for u in j.split(self.chunk):
     a=h[u].requires_grad_()
     l=values(self.head,a,t[u],self.cap).sum()
     grad[u]=torch.autograd.grad(l/n,a)[0]
     loss+=l.detach()
  return loss,grad.view_as(z)

def grouped(head,z,y,idx,n,ch,back16=False):
 h=z.detach().flatten(0,1);t=y.detach().flatten(0,1)
 g=torch.zeros_like(h);loss=h.new_zeros((),dtype=torch.float)
 for j in idx.split(ch):
  a=h[j].requires_grad_()
  if len(j)<ch:
   for u in j.split(16):
    aa=h[u].requires_grad_()
    part=values(head,aa,t[u],None).sum()
    g[u]=torch.autograd.grad(part/n,aa)[0]
    loss+=part.detach()
   continue
  logits=head(a).detach().requires_grad_()
  target=head(t[j])
  ds=[]
  for sf,tf in zip(logits.split(16),target.split(16)):
   lp=tf.float().log_softmax(-1)
   l=torch.nn.functional.kl_div(sf.float().log_softmax(-1),lp,reduction='none',log_target=True).sum(-1).sum()
   ds.append(torch.autograd.grad(l/n,sf)[0])
   loss+=l.detach()
  if back16:
   for u,v in zip(j.split(16),ds):g[u]=v@head.weight
  else:g[j]=torch.cat(ds)@head.weight
 return loss,g.view_as(z)

def strided(head,z,y,idx,n,ch,back16):
 h=z.detach().flatten(0,1);t=y.detach().flatten(0,1)
 g=torch.zeros_like(h);loss=h.new_zeros((),dtype=torch.float)
 def mm(x,w):
  if len(x)%16:return x@w
  return torch.bmm(x.reshape(-1,16,x.shape[1]),w.expand(len(x)//16,-1,-1)).flatten(0,1)
 for j in idx.split(ch):
  if len(j)<ch:
   u=h[j].requires_grad_()
   l=values(head,u,t[j],None)
   g[j]=torch.autograd.grad(l.sum()/n,u)[0]
  else:
   s=mm(h[j],head.weight.T).requires_grad_()
   p=mm(t[j],head.weight.T).float().log_softmax(-1)
   l=torch.nn.functional.kl_div(s.float().log_softmax(-1),p,reduction='none',log_target=True).sum(-1)
   ds=torch.autograd.grad(l.sum()/n,s)[0]
   if back16:
    for u,v in zip(j.split(16),ds.split(16)):g[u]=v@head.weight
   else:g[j]=mm(ds,head.weight)
  for part in l.detach().split(16):loss+=part.sum()
 return loss,g.view_as(z)
