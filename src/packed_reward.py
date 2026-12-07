"""The same Table8 reward, batched over immutable reference/asset routes."""
import torch
from paper_config import PAPER as C,IMPLEMENTATION_CHOICES as I
from math3d import qrot,qangle

def reward(p,s,clock,old,new,kin,geometry):
    with torch.autocast('cuda',enabled=False):
        position,rotation,linear,angular,_=kin;t=clock.long()
        points=p.asset_points[p.route.asset_ids]
        radius=points.square().sum(-1).sqrt().amax(-1).clamp_min(1e-6)
        points=points*(.058/radius)[:,None,None]
        actual=s[:,None,112:115]+qrot(s[:,None,115:119],points)
        expected=p.ref_object_pos[t,None]+qrot(p.ref_object_quat[t,None],points)
        error=(actual-expected).square().sum(-1)
        pcd=torch.exp(-error.topk(3,dim=-1).values.mean(-1)/C.sigma_pcd**2)
        rot=torch.exp(-qangle(s[:,115:119],p.ref_object_quat[t]))
        distances=geometry[0][:,:46].reshape(-1,2,23)[:,:,1:6].flatten(1)
        interaction=torch.exp(-(distances-p.ref_tip_distance[t]).clamp_min(0)/C.sigma_interaction).reshape(-1,2,5).mean(-1)
        wrist_position=torch.exp(-10*(position[:,:,0]-p.ref_mano_wrist_pos[t]).norm(dim=-1))
        wrist_rotation=torch.exp(-3*qangle(rotation[:,:,0],p.ref_mano_wrist_quat[t]))
        tip=torch.exp(-(position[:,:,1:]-p.ref_mano_tips[t]).square().sum(-1)/C.sigma_tip**2).mean(-1)
        reference=p.ref_qpos[t].reshape(-1,2,28)
        bc=torch.exp(-C.bc_kappa*(new['target']-reference).square()/(p.upper-p.lower).clamp_min(1e-4)).mean(-1)
        velocity=(torch.exp(-(s[:,119:122]-p.ref_object_velocity[t]).square().sum(-1)/C.sigma_obj_v**2)[:,None]
                  +torch.exp(-(s[:,122:125]-p.ref_object_angular[t]).square().sum(-1)/C.sigma_obj_w**2)[:,None]
                  +torch.exp(-(linear[:,:,0]-p.ref_wrist_velocity[t]).square().sum(-1)/C.sigma_wrist_v**2)
                  +torch.exp(-(angular[:,:,0]-p.ref_wrist_angular[t]).square().sum(-1)/C.sigma_wrist_w**2))
        a=new['action1'];last=old['action1'];last2=old['action2']
        total=(C.reward_pcd*pcd[:,None]+C.reward_rotation*rot[:,None]+C.reward_velocity*velocity+
               C.reward_interaction*interaction+C.reward_wrist_pos*wrist_position+C.reward_wrist_rot*wrist_rotation+
               C.reward_tip*tip+C.reward_bc*bc+C.penalty_action*a.square().sum(-1)+C.penalty_rate*(a-last).square().sum(-1)+
               C.penalty_wrist_rate*(a[...,:6]-last[...,:6]).square().sum(-1)+C.penalty_jerk*(a-2*last+last2).square().sum(-1))
        return total.mean(-1)/C.control_hz

def termination(p,s,clock,kin,soft=True):
    pe=(s[:,112:115]-p.ref_object_pos[clock]).norm(dim=-1)
    te=(kin[0][:,:,1:]-p.ref_mano_tips[clock]).norm(dim=-1).amax((-1,-2))
    if not soft:return (pe>I['termination_object_position_m'])|(te>I['termination_fingertip_m'])|(clock>=p.cap(clock))
    errors=torch.stack(((pe-I['termination_object_position_m'])/I['soft_termination_width_m'],(te-I['termination_fingertip_m'])/I['soft_termination_width_m']),-1)
    survival=1-torch.sigmoid(errors)
    # Exactly two failure criteria. Explicit product has the same formula
    # while avoiding ProdBackward's data-dependent zero-count CUDA sync.
    chance=1-survival[...,0]*survival[...,1]
    return torch.where(clock>=p.cap(clock),torch.ones_like(chance),chance)
