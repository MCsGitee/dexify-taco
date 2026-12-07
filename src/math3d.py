"""FP32 differentiable rigid transforms; wxyz quaternions throughout."""
import torch
import torch.nn.functional as F

def qmul(a,b):
    a,b=torch.broadcast_tensors(a,b)
    aw,av=a[...,:1],a[...,1:];bw,bv=b[...,:1],b[...,1:]
    return torch.cat((aw*bw-(av*bv).sum(-1,keepdim=True),aw*bv+bw*av+torch.cross(av,bv,dim=-1)),-1)
def qconj(q):return torch.cat((q[...,:1],-q[...,1:]),-1)
def qrot(q,v):
    xyz=q[...,1:];xyz,v=torch.broadcast_tensors(xyz,v)
    t=2*torch.cross(xyz,v,dim=-1)
    return v+q[...,:1]*t+torch.cross(xyz,t,dim=-1)
def qexp(v):
    n=v.square().sum(-1,keepdim=True).clamp_min(1e-16).sqrt()
    return torch.cat((torch.cos(n/2),v*(.5*torch.sinc(n/(2*torch.pi)))),-1)
def qlog(q):
    q=F.normalize(q,dim=-1);q=torch.where(q[...,:1]<0,-q,q)
    n=q[...,1:].square().sum(-1,keepdim=True).clamp_min(1e-16).sqrt()
    return q[...,1:]*(2*torch.atan2(n,q[...,:1])/n)
def rot6(q):
    x=torch.zeros_like(q[...,1:]);x[...,0]=1
    y=torch.zeros_like(x);y[...,1]=1
    return torch.cat((qrot(q,x),qrot(q,y)),-1)
def qangle(a,b):return qlog(qmul(qconj(a),b)).square().sum(-1).clamp_min(1e-16).sqrt()
def relative(p,q,x):return qrot(qconj(q),x-p)
def reflect_p(x):return x*x.new_tensor([1.,-1.,1.])
def reflect_axial(x):return x*x.new_tensor([-1.,1.,-1.])
def reflect_q(q):return q*q.new_tensor([1.,-1.,1.,-1.])
