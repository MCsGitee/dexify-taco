"""Execution-only batched reference/SDF routing, no learned context IDs.

All floating Sharpa trees must be identical. Geometry grids are packed once;
one grid_sample handles every object and every query in the batch. Padding is
discarded before observations/losses and never represents a physical contact.
"""
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from protocol import Protocol
from paper_config import PAPER as C
from geometry import disk_sdf
from math3d import qmul,qconj,qrot,qlog,rot6

class RouteSDF:
    def __init__(self,owner):self.owner=owner
    def world(self,points,position,quaternion):return self.owner.query(points,position,quaternion)

class PackedProtocol(Protocol):
    def __init__(self,protocols,device):
        nn.Module.__init__(self);self.model=protocols[0].model
        self.parents=protocols[0].parents;self.body_joint=protocols[0].body_joint
        self.frames=sum(p.frames for p in protocols);self.route=None;self._object_codes=None
        p0=protocols[0]
        for name,value in p0._buffers.items():
            if name.startswith('ref_') or name in ['frame_end','frame_clip','clip_starts','clip_lengths','clip_supports','object_points','mass_properties']:continue
            self.register_buffer(name,value)
        for p in protocols:
            for name in ['body_pos','body_quat','joint_pos','joint_axis','joint_pos','site_pos','site_quat','site_body','link_bodies','link_local','lower','upper','mirror_action_sign','mirror_local']:
                if not torch.equal(getattr(p,name),getattr(p0,name)):raise ValueError('Robot topology/geometry differs across execution contexts: '+name)
            if not bool((p.ref_active==1).all()):raise ValueError('TACO B2 route must retain both original hand motions')
        assets=[];asset_lookup={};context_assets=[]
        for p in protocols:
            key=(p.sdf.grid.data_ptr(),p.sdf.gradient.data_ptr())
            if key not in asset_lookup:asset_lookup[key]=len(assets);assets.append(p)
            context_assets.append(asset_lookup[key])
        shapes={tuple(p.sdf.grid.shape[-3:]) for p in assets}
        if len(shapes)!=1:raise ValueError('Mixed SDF resolutions need an explicit separate atlas, never resize implicitly')
        shape=next(iter(shapes));atlas=torch.empty(len(assets),4,*shape,device=device)
        for index,p in enumerate(assets):
            atlas[index,:1].copy_(p.sdf.grid[0]);atlas[index,1:].copy_(p.sdf.gradient[0])
        self.register_buffer('atlas',atlas)
        self.register_buffer('asset_lower',torch.stack([p.sdf.lower for p in assets]))
        self.register_buffer('asset_upper',torch.stack([p.sdf.upper for p in assets]))
        self.register_buffer('asset_points',torch.stack([p.object_points for p in assets]))
        self.register_buffer('asset_mass',torch.stack([p.mass_properties for p in assets]))
        self.context_assets_cpu=np.asarray(context_assets,dtype=np.int64)
        self.register_buffer('context_assets',torch.tensor(context_assets,device=device))
        # Alias local slow-reference grids to the atlas; release duplicate grids.
        for context,p in enumerate(protocols):
            i=context_assets[context];p.sdf._buffers['grid']=atlas[i:i+1,:1];p.sdf._buffers['gradient']=atlas[i:i+1,1:]
        offsets=[];clip_offsets=[];offset=clip_offset=0
        for p in protocols:offsets.append(offset);clip_offsets.append(clip_offset);offset+=p.frames;clip_offset+=len(p.clip_starts)
        self.context_offsets_cpu=np.asarray(offsets,dtype=np.int64)
        self.register_buffer('context_offsets',torch.tensor(offsets,device=device))
        for name in ['qpos','object_pos','object_quat','mano_wrist_pos','mano_wrist_quat','mano_joints','mano_tips','velocity','object_velocity','object_angular']:
            self.register_buffer('ref_'+name,torch.cat([getattr(p,'ref_'+name) for p in protocols]))
        self.register_buffer('frame_end',torch.cat([p.frame_end+off for p,off in zip(protocols,offsets)]))
        self.register_buffer('frame_clip',torch.cat([p.frame_clip+off for p,off in zip(protocols,clip_offsets)]))
        self.register_buffer('all_supports',torch.cat([p.clip_supports for p in protocols]))
        self.register_buffer('ref_active',torch.ones(2,device=device))
        with torch.no_grad(),torch.autocast('cuda',enabled=False):
            distances=[]
            for p in protocols:
                parts=[]
                for start in range(0,p.frames,2048):
                    sl=slice(start,start+2048);d,_=p.sdf.world(p.ref_mano_tips[sl].flatten(1,2),p.ref_object_pos[sl],p.ref_object_quat[sl]);parts.append(d)
                distances.append(torch.cat(parts))
            self.register_buffer('ref_tip_distance',torch.cat(distances))
            ids=torch.arange(self.frames,device=device);nxt=self.advance(ids)
            self.register_buffer('ref_wrist_velocity',(self.ref_mano_wrist_pos[nxt]-self.ref_mano_wrist_pos)*C.control_hz)
            angular=qrot(self.ref_mano_wrist_quat,qlog(qmul(qconj(self.ref_mano_wrist_quat),self.ref_mano_wrist_quat[nxt])))*C.control_hz
            self.register_buffer('ref_wrist_angular',angular)
        self.controller=p0.controller;self.sdf=RouteSDF(self)

    def make_route(self,context_ids,global_clock):
        contexts=np.asarray(context_ids,dtype=np.int64);assets=self.context_assets_cpu[contexts]
        counts=np.bincount(assets,minlength=len(self.asset_points));slots=np.empty(len(assets),dtype=np.int64);seen=np.zeros_like(counts)
        for j,asset in enumerate(assets):slots[j]=seen[asset];seen[asset]+=1
        return SimpleNamespace(contexts=contexts,asset_ids_cpu=assets,asset_ids=torch.tensor(assets,device=self.lower.device),
                               slots=slots,max_worlds=int(counts.max()),batch=len(contexts),indices={},
                               clip_ids=self.frame_clip[global_clock.long()])
    def use_route(self,route):self.route=route
    def set_context(self,unused):pass
    def disks(self,batch=None):
        if batch is not None and batch!=self.route.batch:raise ValueError('Batched scene context size mismatch')
        return self.all_supports[self.route.clip_ids]
    def cap(self,clock):return self.frame_end[clock.long()]
    def route_indices(self,points):
        route=self.route
        if points not in route.indices:
            flat=(route.asset_ids_cpu[:,None]*route.max_worlds*points+route.slots[:,None]*points+np.arange(points)[None]).reshape(-1)
            route.indices[points]=torch.tensor(flat,device=self.lower.device)
        return route.indices[points]
    def query(self,points,position,quaternion):
        if len(points)!=self.route.batch:raise ValueError('Query routing changed inside rollout')
        with torch.autocast('cuda',enabled=False):
            local=qrot(qconj(quaternion.float())[:,None],points.float()-position.float()[:,None])
            lo=self.asset_lower[self.route.asset_ids][:,None];hi=self.asset_upper[self.route.asset_ids][:,None]
            normalized=2*(local-lo)/(hi-lo)-1;P=points.shape[1];index=self.route_indices(P)
            query=normalized.new_zeros(len(self.asset_points)*self.route.max_worlds*P,3).index_copy(0,index,normalized.flatten(0,1))
            query=query.reshape(len(self.asset_points),1,1,self.route.max_worlds*P,3)
            values=F.grid_sample(self.atlas,query,align_corners=True,padding_mode='border')
            values=values[:, :,0,0].transpose(1,2).reshape(-1,4).index_select(0,index).reshape(len(points),P,4)
            outside=(local-local.clamp(lo,hi)).square().sum(-1).clamp_min(1e-16).sqrt()
            distance=values[...,0]+outside
            normal=F.normalize(values[...,1:],dim=-1,eps=1e-8)
            return distance,qrot(quaternion.float()[:,None],normal)
    def geometry(self,s,kin=None,probes=False):
        kin=self.kinematics(s) if kin is None else kin;p,R,_,_,links=kin
        points=torch.cat((p,links),2).flatten(1,2)
        if probes:
            query=p[:,:,:,None]+qrot(R[:,:,:,None],self.probe_offset)
            points=torch.cat((points,query.flatten(1,3)),1)
        d,n=self.query(points,s[:,112:115],s[:,115:119]);return d,n
    def phi(self,s,kin,geometry):
        d,n=geometry;R=kin[1]
        d=d[:,:46].reshape(-1,2,23).clamp(*C.contact_band)
        n=qrot(qconj(R[:,:,0,None]),n[:,:46].reshape(-1,2,23,3))
        return torch.cat((d[...,None],n),-1)
    def scene_geometry(self,s,kin=None):
        kin=self.kinematics(s) if kin is None else kin;p=kin[0];points=self.asset_points[self.route.asset_ids,:16]
        world=s[:,None,112:115]+qrot(s[:,None,115:119],points)
        return disk_sdf(torch.cat((world,p.flatten(1,2)),1),self.disks(len(s))).clamp(*C.scene_band)
    def bind_codes(self,code_net):self._object_codes=code_net(self.asset_points,self.asset_mass)
    def world_features(self,s,target,code_net,kin=None,geometry=None):
        kin=self.kinematics(s) if kin is None else kin
        geometry=self.geometry(s,kin) if geometry is None else geometry
        if self._object_codes is None:self.bind_codes(code_net)
        return torch.cat((self.hand_state(s,kin).flatten(1),(target-s[:,:56].reshape(-1,2,28)).flatten(1),
                          self.phi(s,kin,geometry).flatten(1),self.scene_geometry(s,kin),self._object_codes[self.route.asset_ids]),-1)
    def actor_observation(self,s,clock,history,kin=None,geometry=None):
        with torch.autocast('cuda',enabled=False):
            kin=self.kinematics(s) if kin is None else kin;p,R=kin[:2];wp=p[:,:,0];inv=qconj(R[:,:,0])
            geometry=self.geometry(s,kin,True) if geometry is None else geometry
            points=self.asset_points[self.route.asset_ids,:64];current=s[:,None,None,112:115]+qrot(s[:,None,None,115:119],points[:,None])
            at=self.advance(clock);target=self.ref_object_pos[at,None,None]+qrot(self.ref_object_quat[at,None,None],points[:,None])
            pc=self.mirror_vector(qrot(inv[:,:,None],current-wp[:,:,None]))
            dp=self.mirror_vector(qrot(inv[:,:,None],target-current).expand(-1,2,-1,-1))
            probes=geometry[0][:,46:].reshape(-1,2,6,27).clamp(*C.contact_band)
            matrix=self.mirror_local[1]
            if not hasattr(self,'_probe_mirror_dims'):
                matrix=matrix.detach().cpu();self._probe_mirror_dims=tuple(i+2 for i in range(3) if matrix[i,i]<0)
            left=probes[:,1].reshape(-1,6,3,3,3)
            for dim in self._probe_mirror_dims:left=left.flip(dim)
            probes=torch.stack((probes[:,0],left.flatten(-3)),1)
            phi=self.phi(s,kin,geometry);contact=torch.cat((phi[...,:1],self.mirror_vector(phi[...,1:])),dim=-1).flatten(-2)
            reference=self.controller.normalize(self.ref_qpos[clock].reshape(-1,2,28))*self.mirror_action_sign
            return {'history':history,'goal':self.goal_features(s,clock,kin=kin),'reference_action':reference,
                    'pointcloud':torch.cat((pc,dp),-1),'contact':contact,'probes':probes,'active':self.ref_active[None].expand(len(s),-1)}
    def critic_observation(self,s,clock,kin=None,geometry=None):
        with torch.autocast('cuda',enabled=False):
            kin=self.kinematics(s) if kin is None else kin;p,R=kin[:2];wp=p[:,:,0];inv=qconj(R[:,:,0]);t=clock.long()
            geometry=self.geometry(s,kin) if geometry is None else geometry
            op=qrot(inv,self.ref_object_pos[t,None]-s[:,None,112:115]);er=qlog(qmul(qconj(s[:,115:119]),self.ref_object_quat[t]));er=qrot(s[:,115:119],er)
            oq=qrot(inv,er[:,None].expand(-1,2,-1));tips=qrot(inv[:,:,None],self.ref_mano_tips[t]-p[:,:,1:]).flatten(-2)
            raw=self.disks(len(s));centers=qrot(inv[:,:,None],raw[:,None,:,:3]-wp[:,:,None]);attr=raw[:,None,:,3:5].expand(-1,2,-1,-1)
            disks=torch.cat((centers,attr),-1).flatten(-2);phi=self.phi(s,kin,geometry)[:,:,:6].flatten(-2)
            perhand=torch.cat((self.hand_state(s,kin),op,oq,tips,self.goal_features(s,clock,mirror=False,kin=kin),disks,phi),-1)
            points=self.asset_points[self.route.asset_ids];current=s[:,None,112:115]+qrot(s[:,None,115:119],points)
            at=self.advance(clock);target=self.ref_object_pos[at,None]+qrot(self.ref_object_quat[at,None],points)
            cloud=torch.cat((qrot(inv[:,0,None],current-wp[:,0,None]),qrot(inv[:,0,None],target-current)),dim=-1).flatten(1)
            return torch.cat((perhand.flatten(1),cloud,self.ref_active[None].expand(len(s),-1)),dim=-1)

def world_forward(world,p,state,target,kin,geometry):
    x=p.world_features(state,target,world.object_code,kin,geometry)
    delta=world.net((x-world.input_mean)/world.input_std.clamp_min(.01)).float()*world.output_scale
    return p.apply_delta(state,delta,kin)
