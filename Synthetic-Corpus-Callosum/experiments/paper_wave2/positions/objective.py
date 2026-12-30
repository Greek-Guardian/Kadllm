import torch

def values(head, student, teacher):
    logp=head(teacher).float().log_softmax(-1)
    logq=head(student).float().log_softmax(-1)
    return torch.nn.functional.kl_div(logq,logp,log_target=True,reduction='none').sum(-1)

def backward(head, student, teacher, indices, scale, chunk):
    # 仅保留后半模型的一份计算图，逐块求输出隐状态梯度。
    flat=student.detach().flatten(0,1)
    target=teacher.detach().flatten(0,1)
    grad=torch.zeros_like(flat)
    total=student.new_zeros((),dtype=torch.float32)
    for ids in indices.split(chunk):
        x=flat[ids].requires_grad_()
        loss=values(head,x,target[ids]).sum()
        grad[ids]=torch.autograd.grad(loss*scale,x)[0]
        total+=loss.detach()
    student.backward(grad.view_as(student))
    return total
