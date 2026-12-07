"""Differentiable hand/object SDF and analytic horizontal support disks."""
import torch
from torch import nn
import torch.nn.functional as F
from math3d import qconj,qrot

class ObjectSDF(nn.Module):
    def __init__(self,grid,gradient,lower,upper):
        super().__init__()
        # Stored arrays are xyz; torch's volumetric sampler expects zyx.
        self.register_buffer('grid',torch.as_tensor(grid,dtype=torch.float32).permute(2,1,0)[None,None].contiguous())
        self.register_buffer('gradient',torch.as_tensor(gradient,dtype=torch.float32).permute(3,2,1,0)[None].contiguous())
        self.register_buffer('lower',torch.as_tensor(lower,dtype=torch.float32))
        self.register_buffer('upper',torch.as_tensor(upper,dtype=torch.float32))
    def local(self,points):
        shape=points.shape[:-1]
        # One shared immutable grid, batch points folded into the output grid.
        x=2*(points-self.lower)/(self.upper-self.lower)-1
        query=x.reshape(1,1,1,-1,3)
        d=F.grid_sample(self.grid,query,align_corners=True,padding_mode='border').reshape(shape)
        n=F.grid_sample(self.gradient,query,align_corners=True,padding_mode='border').reshape(3,-1).T.reshape(*shape,3)
        # Outside the precomputed domain use distance to the domain boundary;
        # avoids a flat extrapolation with zero positional gradient.
        closest=points.clamp(self.lower,self.upper)
        outside=(points-closest).square().sum(-1).clamp_min(1e-16).sqrt()
        d=d+outside
        return d,F.normalize(n,dim=-1,eps=1e-8)
    def world(self,points,position,quaternion):
        local=qrot(qconj(quaternion)[...,None,:],points-position[...,None,:])
        d,n=self.local(local)
        return d,qrot(quaternion[...,None,:],n)

def disk_sdf(points,disks):
    """Union of capped horizontal cylinders; disks are x,y,top,radius,thickness."""
    if disks.shape[-2]==0:raise ValueError('Paper scene requires the actual support disks')
    p=points[...,None,:]
    center=torch.stack((disks[...,0],disks[...,1],disks[...,2]-disks[...,4]/2),-1)
    if disks.ndim==3:
        center=center[:,None]
        disks=disks[:,None]
    diff=p-center
    radial=diff[...,:2].square().sum(-1).clamp_min(1e-16).sqrt()-disks[...,3]
    vertical=diff[...,2].abs()-disks[...,4]/2
    q=torch.stack((radial,vertical),-1)
    outside=q.clamp_min(0).square().sum(-1).clamp_min(1e-16).sqrt()
    return (outside+q.amax(-1).clamp_max(0)).amin(-1)

def local_probe_offsets(device):
    v=torch.arange(-1,2,device=device,dtype=torch.float32)*.015
    return torch.cartesian_prod(v,v,v)
