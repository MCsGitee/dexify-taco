"""Dexify Equations 8/10/11 and Table8, evaluated after the controller/LPF."""
import torch
from paper_config import PAPER as C
from math3d import qrot,qangle,qconj

def reward(protocol,previous,state,clock,old_memory,new_memory,kin=None):
    t=clock.long().clamp(max=protocol.frames-1)
    p,R,lv,av,_=protocol.kinematics(state) if kin is None else kin
    points=protocol.object_points
    radius=points.square().sum(-1).sqrt().max().clamp_min(1e-6)
    points=points*(.058/radius)
    actual=state[:,None,112:115]+qrot(state[:,None,115:119],points[None])
    expected=protocol.ref_object_pos[t,None]+qrot(protocol.ref_object_quat[t,None],points[None])
    errors=(actual-expected).square().sum(-1)
    rpcd=torch.exp(-errors.topk(3,dim=-1).values.mean(-1)/(C.sigma_pcd**2))
    rrot=torch.exp(-qangle(state[:,115:119],protocol.ref_object_quat[t]))
    distance,_=protocol.sdf.world(p[:,:,1:].flatten(1,2),state[:,112:115],state[:,115:119])
    refdistance,_=protocol.sdf.world(protocol.ref_mano_tips[t].flatten(1,2),protocol.ref_object_pos[t],protocol.ref_object_quat[t])
    rint=torch.exp(-(distance-refdistance).clamp_min(0)/C.sigma_interaction).reshape(-1,2,5).mean(-1)
    rwp=torch.exp(-10*(p[:,:,0]-protocol.ref_mano_wrist_pos[t]).norm(dim=-1))
    rwr=torch.exp(-3*qangle(R[:,:,0],protocol.ref_mano_wrist_quat[t]))
    rtip=torch.exp(-(p[:,:,1:]-protocol.ref_mano_tips[t]).square().sum(-1)/(C.sigma_tip**2)).mean(-1)
    qpd=new_memory['target'];qref=protocol.ref_qpos[t].reshape(-1,2,28)
    joint_range=(protocol.upper-protocol.lower).clamp_min(1e-4)
    rbc=torch.exp(-C.bc_kappa*(qpd-qref).square()/joint_range).mean(-1)
    dt=1/C.control_hz
    next_t=protocol.advance(t)
    wrv=(protocol.ref_mano_wrist_pos[next_t]-protocol.ref_mano_wrist_pos[t])/dt
    from math3d import qmul,qlog
    wrw=qrot(protocol.ref_mano_wrist_quat[t],qlog(qmul(qconj(protocol.ref_mano_wrist_quat[t]),protocol.ref_mano_wrist_quat[next_t])))/dt
    rvel=(torch.exp(-(state[:,119:122]-protocol.ref_object_velocity[t]).square().sum(-1)/C.sigma_obj_v**2)[:,None]
          +torch.exp(-(state[:,122:125]-protocol.ref_object_angular[t]).square().sum(-1)/C.sigma_obj_w**2)[:,None]
          +torch.exp(-(lv[:,:,0]-wrv).square().sum(-1)/C.sigma_wrist_v**2)
          +torch.exp(-(av[:,:,0]-wrw).square().sum(-1)/C.sigma_wrist_w**2))
    a=new_memory['action1'];last=old_memory['action1'];last2=old_memory['action2']
    magnitude=a.square().sum(-1)
    rate=(a-last).square().sum(-1)
    wrist_rate=(a[...,:6]-last[...,:6]).square().sum(-1)
    jerk=(a-2*last+last2).square().sum(-1)
    total=(C.reward_pcd*rpcd[:,None]+C.reward_rotation*rrot[:,None]+C.reward_velocity*rvel+
           C.reward_interaction*rint+C.reward_wrist_pos*rwp+C.reward_wrist_rot*rwr+
           C.reward_tip*rtip+C.reward_bc*rbc+C.penalty_action*magnitude+
           C.penalty_rate*rate+C.penalty_wrist_rate*wrist_rate+C.penalty_jerk*jerk)
    active=protocol.ref_active
    result=(total*active).sum(-1)/active.sum().clamp_min(1)*dt
    terms={'pcd':rpcd,'rotation':rrot,'velocity':rvel.mean(-1),'interaction':rint.mean(-1),
           'tip':rtip.mean(-1),'bc':rbc.mean(-1),'action_rate':rate.mean(-1),
           'wrist_rate':wrist_rate.mean(-1),'jerk':jerk.mean(-1)}
    return result,terms

def termination(protocol,state,clock,soft=True,kin=None):
    # Numerical thresholds are not supplied in the PDF. Kept explicit in the
    # implementation choices instead of being attributed to the paper.
    from paper_config import IMPLEMENTATION_CHOICES as I
    p,_,_,_,_=protocol.kinematics(state) if kin is None else kin;t=clock.long().clamp(max=protocol.frames-1)
    pe=(state[:,112:115]-protocol.ref_object_pos[t]).norm(dim=-1)
    tip_error=(p[:,:,1:]-protocol.ref_mano_tips[t]).norm(dim=-1)
    tip_error=tip_error*protocol.ref_active[None,:,None]
    te=tip_error.amax((-1,-2))
    if soft:
        x=torch.stack(((pe-I['termination_object_position_m'])/I['soft_termination_width_m'],(te-I['termination_fingertip_m'])/I['soft_termination_width_m']),-1)
        probability=1-torch.prod(1-torch.sigmoid(x),-1)
        return torch.where(clock>=protocol.cap(clock),torch.ones_like(probability),probability)
    return (pe>I['termination_object_position_m'])|(te>I['termination_fingertip_m'])|(clock>=protocol.cap(clock))
