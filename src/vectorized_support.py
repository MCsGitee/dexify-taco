"""Opt-in exact four-support update, no changed clip/reset/noise sampling."""
from types import MethodType
import torch,warp as wp

@torch.no_grad()
def update_support(self,indices):
    if not len(indices):return
    p=self.protocol;disks=p.clip_supports[self.clip_ids[indices]]
    valid=disks[...,3]>0
    radius=torch.where(valid,disks[...,3],torch.full_like(disks[...,3],.001));half=disks[...,4]/2
    pos=disks[...,:3].clone();pos[...,2]=torch.where(valid,pos[...,2]-half,torch.full_like(half,-100)-half)
    size=torch.zeros(len(indices),4,3,device=self.device);size[...,0]=radius;size[...,1]=half
    ix=indices[:,None];gid=self._support_geom_ids[None,:];a=self._support_arrays
    a['geom_pos'][ix,gid]=pos;a['geom_size'][ix,gid]=size
    a['geom_aabb'][ix,gid,0]=0
    a['geom_aabb'][ix,gid,1]=torch.stack((radius,radius,half),-1)
    a['geom_rbound'][ix,gid]=torch.sqrt(radius.square()+half.square())

def enable(groups):
    for g in groups:
        e=g.env
        e._support_geom_ids=torch.tensor([e.protocol.model.geom('support_'+str(i)).id for i in range(4)],device=e.device,dtype=torch.long)
        e._support_arrays={n:wp.to_torch(getattr(e.model,n)) for n in ['geom_pos','geom_size','geom_aabb','geom_rbound']}
        e.update_support=MethodType(update_support,e)
