"""Per-object references with per-environment clip identity and native supports.

Clip IDs route immutable reference/asset context only. They are never neural
inputs. Every lookahead, termination and replay window respects clip ends.
"""
from pathlib import Path
import torch, numpy as np
import mujoco_warp as mw
import warp as wp
from protocol import Protocol
from warp_env import WarpEnvironment

class MultiClipProtocol(Protocol):
    def __init__(self,folder,device='cuda'):
        # Base constructor expects one support array while constructing FK;
        # packed reference has the first clip there and all supports separate.
        super().__init__(folder,device)
        with np.load(Path(folder)/'reference.npz') as z:
            for name in ['clip_starts','clip_lengths','clip_supports','frame_clip']:
                self.register_buffer(name,torch.as_tensor(z[name].copy(),device=device,dtype=torch.float32 if name=='clip_supports' else torch.long))
        ends=self.clip_starts+self.clip_lengths-1
        self.register_buffer('frame_end',ends[self.frame_clip])
        self.ref_velocity[ends]=0;self.ref_object_velocity[ends]=0;self.ref_object_angular[ends]=0
        from clip_sampling import ClipBins
        self.bins=ClipBins(self.clip_starts,self.clip_lengths,self.lower.device)
        self.context=None
    def cap(self,clock):return self.frame_end[clock.long().clamp(0,self.frames-1)]
    def set_context(self,clips):self.context=clips.long() if clips is not None else None
    def disks(self,batch=None):
        if self.context is None:return self.ref_support_disks
        if batch is not None and len(self.context)!=batch:raise ValueError('Object scene context batch size mismatch')
        return self.clip_supports[self.context]
    def sample_reset(self,indices=None):
        n=len(indices) if indices is not None else 1
        frame=self.bins.sample(n)
        return self.frame_clip[frame],frame

class MultiClipWorlds(WarpEnvironment):
    def __init__(self,protocol,num_envs):
        self.clip_ids=torch.zeros(num_envs,device=protocol.lower.device,dtype=torch.long)
        self._support_batch_ready=False
        super().__init__(protocol,num_envs)
        self.assign_random_clips(torch.arange(num_envs,device=self.device))

    def create_model(self,protocol):
        return mw.put_model(protocol.model,batch_sizes={k:self.num_envs for k in ['geom_pos','geom_size','geom_aabb','geom_rbound']})

    def assign_random_clips(self,indices,absolute_frames=None):
        p=self.protocol
        if absolute_frames is None:
            clips,absolute_frames=p.sample_reset(indices)
        else:clips=p.frame_clip[absolute_frames]
        self.clip_ids[indices]=clips
        self.update_support(indices)
        self.reset(indices,absolute_frames)
        p.set_context(self.clip_ids)

    def update_support(self,indices):
        p=self.protocol;disks=p.clip_supports[self.clip_ids[indices]]
        for i in range(4):
            gid=p.model.geom('support_'+str(i)).id
            size=torch.zeros(len(indices),3,device=self.device)
            valid=disks[:,i,3]>0
            radius=torch.where(valid,disks[:,i,3],torch.full_like(disks[:,i,3],.001))
            half=disks[:,i,4]/2
            pos=disks[:,i,:3].clone();pos[:,2]=torch.where(valid,pos[:,2]-half,torch.full_like(half,-100)-half)
            size[:,0]=radius;size[:,1]=half
            wp.to_torch(self.model.geom_pos)[indices,gid]=pos
            wp.to_torch(self.model.geom_size)[indices,gid]=size
            aabb=wp.to_torch(self.model.geom_aabb)
            aabb[indices,gid,0]=0
            aabb[indices,gid,1]=torch.stack((radius,radius,half),-1)
            wp.to_torch(self.model.geom_rbound)[indices,gid]=torch.sqrt(radius.square()+half.square())

    def step(self,residual,explore=True):
        self.protocol.set_context(self.clip_ids)
        result=super().step(residual,explore)
        self.clock=self.protocol.advance(result[3])
        return result
