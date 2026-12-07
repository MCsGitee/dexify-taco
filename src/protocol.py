"""Compact physical representation, hand-relative features and exact Torch FK.

No solver acceleration cache, body-force decoder, contact-classification gate,
future ground-truth contact input or learned object identity is used.
"""
from pathlib import Path
import numpy as np
import mujoco
import torch
from torch import nn
import torch.nn.functional as F
from paper_config import PAPER as C
from geometry import ObjectSDF,disk_sdf,local_probe_offsets
from math3d import qmul,qconj,qrot,qexp,qlog,qangle,rot6
from controller import Controller

SIDES=('right','left');FINGERS=('thumb','index','middle','ring','pinky')

class Protocol(nn.Module):
    hand_actions=28
    state_dim=125
    prediction_dim=124
    phi_per_hand=92
    hand_frame_dim=97
    goal_dim=580
    world_input_dim=422
    # Per hand:69 state +3 position error +3 qlog rotation error +15 tips
    # +580 future +20 support +24 phi-tip =714.
    # + 128 points*(pos3 + displacement3) + activity flags2.
    critic_dim=2*(69+3+3+15+580+20+24)+768+2

    def __init__(self,folder,device='cuda'):
        super().__init__();folder=Path(folder)
        self.model=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
        m=self.model
        if m.nq!=63 or m.nv!=62 or m.nu!=56:raise ValueError(f'Unexpected compact physical topology {(m.nq,m.nv,m.nu)}')
        self.parents=m.body_parentid.tolist();self.body_joint=[[] for _ in range(m.nbody)]
        for j in range(m.njnt):
            if int(m.jnt_type[j])==mujoco.mjtJoint.mjJNT_FREE:continue
            self.body_joint[int(m.jnt_bodyid[j])].append((int(m.jnt_type[j]),int(m.jnt_qposadr[j]),int(m.jnt_dofadr[j]),j))
        def reg(n,x,dtype=torch.float32):self.register_buffer(n,torch.as_tensor(np.array(x,copy=True),dtype=dtype))
        # Immutable device constants: no tiny host-to-device copies inside H24
        # or a CUDA graph. These buffers are not learned model parameters.
        reg('gravity_constant',[0.,0.,-1.]);reg('axial_mirror_constant',[1.,-1.])
        reg('body_pos',m.body_pos);reg('body_quat',m.body_quat);reg('joint_pos',m.jnt_pos);reg('joint_axis',m.jnt_axis);reg('qzero',m.qpos0)
        reg('site_pos',m.site_pos);reg('site_quat',m.site_quat);reg('site_body',m.site_bodyid,torch.long)
        indices=[];palms=[];tips=[];sample_body=[];sample_local=[]
        for side in SIDES:
            joints=[j for j in range(m.njnt) if (m.joint(j).name or '').startswith(('R_forearm' if side=='right' else 'L_forearm',side+'_')) and m.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE]
            if len(joints)!=28:raise ValueError('Unrecognized Sharpa joint names')
            indices.append([int(m.jnt_qposadr[j]) for j in joints])
            palm=m.site(side+'_palm').id;tip=[m.site('track_hand_'+side+'_'+f+'_tip').id for f in FINGERS]
            palms.append(palm);tips.append(tip)
            # Physical finger links, deterministic 17-point subset. Point
            # placement is explicit because the PDF does not give asset sites.
            bodies=[]
            for b in range(m.nbody):
                name=m.body(b).name or ''
                geoms=np.flatnonzero(m.geom_bodyid==b)
                if name.startswith(side+'_') and any(f in name for f in FINGERS) and any(m.geom_contype[g] for g in geoms):bodies.append(b)
            if len(bodies)<17:raise ValueError('Fewer than 17 physical finger links')
            select=np.linspace(0,len(bodies)-1,17).round().astype(int)
            b=[bodies[i] for i in select]
            sample_body.append(b);sample_local.append(m.body_ipos[b].copy())
        reg('robot_indices',indices,torch.long);reg('palm_sites',palms,torch.long);reg('tip_sites',tips,torch.long)
        reg('link_bodies',sample_body,torch.long);reg('link_local',sample_local)
        # Actuator target order is explicitly mapped to joint state order.
        reg('act_qindex',m.jnt_qposadr[m.actuator_trnid[:,0]],torch.long)
        robot_range=np.array([m.jnt_range[m.joint_dof].tolist()]) if False else m.jnt_range[:56]
        reg('lower',robot_range[:,0].reshape(2,28));reg('upper',robot_range[:,1].reshape(2,28))
        d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        S=np.diag([1.,-1.,1.]);Rr=d.site_xmat[palms[0]].reshape(3,3);Rl=d.site_xmat[palms[1]].reshape(3,3)
        reg('mirror_local',np.stack([np.eye(3),Rr.T@S@Rl]))
        sign=np.ones((2,28),np.float32)
        jright=[j for j in range(m.njnt) if m.jnt_qposadr[j] in indices[0]]
        jleft=[j for j in range(m.njnt) if m.jnt_qposadr[j] in indices[1]]
        for k,(jr,jl) in enumerate(zip(jright,jleft)):
            transformed=S@d.xaxis[jl]
            if m.jnt_type[jl]==mujoco.mjtJoint.mjJNT_HINGE:transformed=-transformed
            dot=float(transformed@d.xaxis[jr])
            if abs(dot)<.99:raise ValueError('Left/right joint reflection is not a sign flip: '+str((m.joint(jr).name,m.joint(jl).name,dot)))
            sign[1,k]=1. if dot>=0 else -1.
        reg('mirror_action_sign',sign)
        with np.load(folder/'reference.npz',allow_pickle=False) as z:
            for k in z.files:
                if z[k].dtype.kind not in ('U','S','O'):reg('ref_'+k,z[k])
        with np.load(folder/'geometry.npz',allow_pickle=False) as z:
            self.sdf=ObjectSDF(z['sdf'],z['gradient'],z['lower'],z['upper'])
            reg('object_points',z['points'])
        ob=m.body('object').id;self.object_body=ob
        mass=m.body_mass[ob]
        axes=np.empty(9);mujoco.mju_quat2Mat(axes,m.body_iquat[ob]);axes=axes.reshape(3,3)
        inertia=axes@np.diag(m.body_inertia[ob]/mass)@axes.T
        # Symmetric inertia tensor packed as xx,yy,zz,xy,xz,yz in body frame.
        reg('mass_properties',np.r_[np.log(mass),m.body_ipos[ob],inertia[0,0],inertia[1,1],inertia[2,2],inertia[0,1],inertia[0,2],inertia[1,2]])
        reg('probe_offset',local_probe_offsets('cpu').numpy())
        self.to(device);self.controller=Controller(self.lower,self.upper)
        self.frames=len(self.ref_qpos)
        self._build_reference_velocities()

    def _build_reference_velocities(self):
        q=self.ref_qpos;v=torch.cat(((q[1:]-q[:-1])*60,torch.zeros_like(q[:1])),0)
        p=self.ref_object_pos;r=self.ref_object_quat
        lv=torch.cat(((p[1:]-p[:-1])*60,torch.zeros_like(p[:1])),0)
        av=qrot(r[:-1],qlog(qmul(qconj(r[:-1]),r[1:])))*60
        av=torch.cat((av,torch.zeros_like(av[:1])),0)
        self.register_buffer('ref_velocity',v)
        self.register_buffer('ref_object_velocity',lv)
        self.register_buffer('ref_object_angular',av)

    def cap(self,clock):return torch.full_like(clock,self.frames-1)
    def advance(self,clock,ahead=1):return torch.minimum(clock.long()+ahead,self.cap(clock))
    def disks(self,batch=None):return self.ref_support_disks

    def fk(self,q,v=None):
        compiled=getattr(self,'_compiled_fk',None)
        if compiled is not None and v is not None:return compiled(q,v)
        from batched_fk import fk
        return fk(self,q,v)

    def fk_sequential(self,q,v=None):
        B=len(q);zero=q.new_zeros(B,3);ident=q.new_tensor([1,0,0,0]).expand(B,4)
        positions=[zero];rotations=[ident];linear=[zero];angular=[zero]
        for b in range(1,self.model.nbody):
            parent=self.parents[b];R=qmul(rotations[parent],self.body_quat[b].expand(B,4))
            off=qrot(rotations[parent],self.body_pos[b]);p=positions[parent]+off
            vel=linear[parent]+torch.cross(angular[parent],off,dim=-1);omega=angular[parent]
            for typ,qa,va,j in self.body_joint[b]:
                ax=qrot(R,self.joint_axis[j]);anchor=self.joint_pos[j]
                if typ==mujoco.mjtJoint.mjJNT_SLIDE:
                    off=ax*(q[:,qa:qa+1]-self.qzero[qa]);p=p+off
                    vel=vel+torch.cross(omega,off,dim=-1)+(ax*v[:,va:va+1] if v is not None else 0)
                else:
                    Rnew=qmul(R,qexp(self.joint_axis[j]*(q[:,qa:qa+1]-self.qzero[qa])))
                    wnew=omega+(ax*v[:,va:va+1] if v is not None else 0)
                    old=qrot(R,anchor);new=qrot(Rnew,anchor)
                    p=p+old-new;vel=vel+torch.cross(omega,old,dim=-1)-torch.cross(wnew,new,dim=-1)
                    R=Rnew;omega=wnew
            positions.append(p);rotations.append(R);linear.append(vel);angular.append(omega)
        bp=torch.stack(positions,1);br=torch.stack(rotations,1);bv=torch.stack(linear,1);bw=torch.stack(angular,1)
        # Actual object is a free body at the end, not needed for robot FK.
        sid=torch.cat((self.palm_sites[:,None],self.tip_sites),1)
        body=self.site_body[sid];R=qmul(br[:,body],self.site_quat[sid])
        off=qrot(br[:,body],self.site_pos[sid]);p=bp[:,body]+off
        vel=bv[:,body]+torch.cross(bw[:,body],off,dim=-1)
        links=bp[:,self.link_bodies]+qrot(br[:,self.link_bodies],self.link_local)
        return p,R,vel,bw[:,body],links

    def kinematics(self,s):return self.fk(s[:,:56],s[:,56:112])
    def reference_state(self,t):
        t=t.long().clamp(0,self.frames-1)
        return torch.cat((self.ref_qpos[t],self.ref_velocity[t],self.ref_object_pos[t],self.ref_object_quat[t],self.ref_object_velocity[t],self.ref_object_angular[t]),-1)
    def initial_state(self,t):return self.reference_state(t).clone()
    def state_error(self,p,t):
        return torch.cat((p[:,:112]-t[:,:112],p[:,112:115]-t[:,112:115],qlog(qmul(qconj(t[:,115:119]),p[:,115:119])),p[:,119:125]-t[:,119:125]),-1)
    def apply_delta(self,s,d,kin=None):
        _,wq,_,_,_=self.kinematics(s) if kin is None else kin;qr=wq[:,0,0]
        return torch.cat((s[:,:112]+d[:,:112],s[:,112:115]+qrot(qr,d[:,112:115]),F.normalize(qmul(s[:,115:119],qexp(d[:,115:118])),dim=-1),s[:,119:122]+qrot(qr,d[:,118:121]),s[:,122:125]+qrot(qr,d[:,121:124])),-1)
    def measured_delta(self,s,n):
        _,wq,_,_,_=self.kinematics(s);inv=qconj(wq[:,0,0])
        return torch.cat((n[:,:112]-s[:,:112],qrot(inv,n[:,112:115]-s[:,112:115]),qlog(qmul(qconj(s[:,115:119]),n[:,115:119])),qrot(inv,n[:,119:122]-s[:,119:122]),qrot(inv,n[:,122:125]-s[:,122:125])),-1)

    def contact_geometry(self,s,kin=None):
        p,R,_,_,links=self.kinematics(s) if kin is None else kin
        probes=torch.cat((p,links),2) # B,2,23,3
        distance,normal=self.sdf.world(probes.flatten(1,2),s[:,112:115],s[:,115:119])
        distance=distance.reshape(-1,2,23).clamp(*C.contact_band)
        normal=normal.reshape(-1,2,23,3);normal=qrot(qconj(R[:,:,0,None,:]),normal)
        return torch.cat((distance[...,None],normal),-1)
    def scene_geometry(self,s,kin=None):
        p,R,_,_,_=self.kinematics(s) if kin is None else kin
        object_points=s[:,112:115,None].transpose(1,2)+qrot(s[:,115:119,None].transpose(1,2),self.object_points[:16])
        samples=torch.cat((object_points,p.flatten(1,2)),1)
        return disk_sdf(samples,self.disks(len(s))).clamp(*C.scene_band)
    def hand_state(self,s,kin=None):
        p,R,lv,av,_=self.kinematics(s) if kin is None else kin
        wr=R[:,:,0];wp=p[:,:,0];inv=qconj(wr)
        op=qrot(inv,s[:,None,112:115]-wp);oq=qmul(inv,s[:,None,115:119])
        gravity=qrot(inv,self.gravity_constant.expand(len(s),2,3))
        joint=s[:,:56].reshape(-1,2,28);vel=s[:,56:112].reshape(-1,2,28)
        return torch.cat((wp[...,2:3],gravity,qrot(inv,lv[:,:,0]),qrot(inv,av[:,:,0]),op,rot6(oq),qrot(inv,s[:,None,119:122]),qrot(inv,s[:,None,122:125]),joint[...,6:],vel[...,6:]),-1)
    def world_features(self,s,target,code_net,kin=None):
        kin=self.kinematics(s) if kin is None else kin;u=self.hand_state(s,kin).flatten(1)
        action=(target-s[:,:56].reshape(-1,2,28)).flatten(1)
        phi=self.contact_geometry(s,kin).flatten(1);psi=self.scene_geometry(s,kin)
        code=code_net(self.object_points[None],self.mass_properties[None]).expand(len(s),-1)
        x=torch.cat((u,action,phi,psi,code),-1)
        if x.shape[-1]!=self.world_input_dim:raise ValueError(f'WM feature dimension {x.shape[-1]} != {self.world_input_dim}')
        return x

    def mirror_vector(self,v,axial=False):
        out=torch.einsum('hij,bh...j->bh...i',self.mirror_local,v)
        if axial:
            sign=self.axial_mirror_constant.reshape(1,2,*([1]*(v.ndim-2)))
            out=out*sign
        return out
    def mirror_rotation6(self,r):
        # A R A^T converted directly to its first two columns.
        x=r[...,:3];y=r[...,3:];z=torch.cross(x,y,dim=-1);matrix=torch.stack((x,y,z),-1)
        A=self.mirror_local.reshape(1,2,*([1]*(matrix.ndim-4)),3,3)
        rotated=A@matrix@A.transpose(-1,-2)
        return torch.cat((rotated[...,0],rotated[...,1]),-1)
    def hand_frame(self,s,action,kin=None):
        kin=self.kinematics(s) if kin is None else kin;p,R,lv,av,_=kin;wr=R[:,:,0];wp=p[:,:,0];inv=qconj(wr)
        joint=(s[:,:56].reshape(-1,2,28)*self.mirror_action_sign)[...,6:]
        vel=(s[:,56:112].reshape(-1,2,28)*self.mirror_action_sign)[...,6:]
        op=self.mirror_vector(qrot(inv,s[:,None,112:115]-wp))
        oq=self.mirror_rotation6(rot6(qmul(inv,s[:,None,115:119])))
        ov=self.mirror_vector(qrot(inv,s[:,None,119:122]));ow=self.mirror_vector(qrot(inv,s[:,None,122:125]),True)
        grav=self.mirror_vector(qrot(inv,self.gravity_constant.expand(len(s),2,3)))
        wv=self.mirror_vector(qrot(inv,lv[:,:,0]));ww=self.mirror_vector(qrot(inv,av[:,:,0]),True)
        result=torch.cat((joint,vel,action*self.mirror_action_sign,op,oq,ov,ow,wp[...,2:3],grav,wv,ww),-1)
        assert result.shape[-1]==self.hand_frame_dim,result.shape
        return result
    def noisy_hand_frame(self,s,action,kin=None):
        result=self.hand_frame(s,action,kin)
        # Explicitly sourced from SuperMimic PROPRIO_NOISE_HALF_WIDTHS.
        # No fictitious noise is assigned to object motion or action memory.
        widths=result.new_zeros(self.hand_frame_dim)
        widths[:22]=.01;widths[22:44]=.5;widths[88:91]=.05;widths[94:97]=.2
        return result+(2*torch.rand_like(result)-1)*widths
    def goal_features(self,s,clock,mirror=True,kin=None):
        p,R,_,_,_=self.kinematics(s) if kin is None else kin;inv=qconj(R[:,:,0]);wp=p[:,:,0]
        # Broadcast all ten future frames; flatten time in the original order.
        t=self.advance(clock[:,None],torch.arange(1,11,device=clock.device)[None,:])
        qref=self.ref_qpos[t].reshape(-1,10,2,28).transpose(1,2)[...,6:]
        refw=self.ref_mano_wrist_pos[t].transpose(1,2)
        refr=self.ref_mano_wrist_quat[t].transpose(1,2)
        wristpos=qrot(inv[:,:,None],refw-wp[:,:,None])
        wristrot=qlog(qmul(inv[:,:,None],refr))
        tips=qrot(inv[:,:,None,None],self.ref_mano_tips[t].transpose(1,2)-wp[:,:,None,None])
        op=qrot(inv[:,:,None],self.ref_object_pos[t][:,None]-wp[:,:,None])
        oq=rot6(qmul(inv[:,:,None],self.ref_object_quat[t][:,None]))
        ov=qrot(inv[:,:,None],self.ref_object_velocity[t][:,None])
        ow=qrot(inv[:,:,None],self.ref_object_angular[t][:,None])
        if mirror:
            qref=qref*self.mirror_action_sign[None,:,None,6:]
            wristpos=self.mirror_vector(wristpos);wristrot=self.mirror_vector(wristrot,True)
            tips=self.mirror_vector(tips);op=self.mirror_vector(op)
            oq=self.mirror_rotation6(oq);ov=self.mirror_vector(ov);ow=self.mirror_vector(ow,True)
        result=torch.cat((qref,wristpos,wristrot,tips.flatten(-2),op,oq,ov,ow),-1).flatten(-2)
        assert result.shape[-1]==self.goal_dim,result.shape
        return result
    def actor_observation(self,s,clock,history,kin=None):
        kin=self.kinematics(s) if kin is None else kin;p,R,_,_,_=kin;inv=qconj(R[:,:,0]);wp=p[:,:,0]
        points=self.object_points[:64]
        current=s[:,None,None,112:115]+qrot(s[:,None,None,115:119],points[None,None])
        at=self.advance(clock)
        target=self.ref_object_pos[at,None,None]+qrot(self.ref_object_quat[at,None,None],points[None,None])
        pc=self.mirror_vector(qrot(inv[:,:,None,:],current-wp[:,:,None]))
        dp=self.mirror_vector(qrot(inv[:,:,None,:],target-current).expand(-1,2,-1,-1))
        localpoints=p[:,:,:,None,:]+qrot(R[:,:,:,None,:],self.probe_offset)
        distances,_=self.sdf.world(localpoints.flatten(1,3),s[:,112:115],s[:,115:119])
        probes=distances.reshape(-1,2,6,27).clamp(*C.contact_band)
        # Reflection of a local probe grid is implemented by querying points
        # expressed with the inverse canonical hand reflection, not by hiding
        # the original hand's ordering from a shared network.
        if not hasattr(self,'_probe_mirror_dims'):
            matrix=self.mirror_local[1].detach().cpu()
            if (matrix-torch.diag(torch.diag(matrix))).abs().max()>=1e-4:
                raise ValueError('Non-axis-aligned left local mirror requires explicit probe resampling')
            self._probe_mirror_dims=tuple(dim+2 for dim in range(3) if matrix[dim,dim]<0)
        if True:
            left=probes[:,1].reshape(-1,6,3,3,3)
            for dim in self._probe_mirror_dims:left=left.flip(dim)
            probes=torch.stack((probes[:,0],left.flatten(-3)),1)
        phi=self.contact_geometry(s,kin);mirrorn=self.mirror_vector(phi[...,1:])
        contact=torch.cat((phi[...,:1],mirrorn),-1).flatten(-2)
        current_reference=self.controller.normalize(self.ref_qpos[clock.long().clamp(max=self.frames-1)].reshape(-1,2,28))*self.mirror_action_sign
        return {'history':history,'goal':self.goal_features(s,clock,kin=kin),'reference_action':current_reference,'pointcloud':torch.cat((pc,dp),-1),
                'contact':contact,'probes':probes,'active':self.ref_active[None].expand(len(s),-1)}
    def critic_observation(self,s,clock,kin=None):
        kin=self.kinematics(s) if kin is None else kin;p,R,_,_,_=kin;inv=qconj(R[:,:,0]);wp=p[:,:,0]
        t=clock.long().clamp(max=self.frames-1);u=self.hand_state(s,kin)
        op=qrot(inv,self.ref_object_pos[t][:,None]-s[:,None,112:115])
        object_error=qlog(qmul(qconj(s[:,115:119]),self.ref_object_quat[t]))
        world_error=qrot(s[:,115:119],object_error)
        oq=qrot(inv,world_error[:,None].expand(-1,2,-1))
        tips=qrot(inv[:,:,None,:],self.ref_mano_tips[t]-p[:,:,1:]).flatten(-2)
        goal=self.goal_features(s,clock,mirror=False,kin=kin)
        raw=self.disks(len(s))
        if raw.ndim==2:raw=raw[None].expand(len(s),-1,-1)
        centers=raw[...,:3]
        local=qrot(inv[:,:,None,:],centers[:,None]-wp[:,:,None,:])
        attributes=raw[:,None,:,3:5].expand(-1,2,-1,-1)
        disks=F.pad(torch.cat((local,attributes),-1).flatten(-2),(0,20-raw.shape[1]*5))
        phi=self.contact_geometry(s,kin)[:,:,:6].flatten(-2)
        perhand=torch.cat((u,op,oq,tips,goal,disks,phi),-1)*self.ref_active[None,:,None]
        points=self.object_points
        current=s[:,None,112:115]+qrot(s[:,None,115:119],points[None])
        at=self.advance(clock)
        target=self.ref_object_pos[at,None]+qrot(self.ref_object_quat[at,None],points[None])
        pc=qrot(inv[:,0,None],current-wp[:,0,None]);dp=qrot(inv[:,0,None],target-current)
        result=torch.cat((perhand.flatten(1),torch.cat((pc,dp),-1).flatten(1)*self.ref_active[0],self.ref_active[None].expand(len(s),-1)),-1)
        assert result.shape[-1]==self.critic_dim,(result.shape,self.critic_dim)
        return result
