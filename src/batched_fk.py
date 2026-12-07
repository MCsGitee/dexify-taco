"""Same native joint transforms, evaluated in parallel by tree depth.

Only scheduling changes: joint anchors, body frames, velocities and gradients
follow Protocol.fk exactly. No approximation or learned geometry is introduced.
"""
import torch
from math3d import qmul,qrot,qexp

def prepare(protocol):
    device=protocol.body_pos.device
    slots=[]
    for slot in range(max(map(len,protocol.body_joint))):
        rows=[(b,*joints[slot]) for b,joints in enumerate(protocol.body_joint) if len(joints)>slot]
        slots.append(tuple(torch.tensor([r[k] for r in rows],device=device,dtype=torch.long) for k in range(5)))
    depths=[0]*protocol.model.nbody
    for b in range(1,len(depths)):depths[b]=depths[protocol.parents[b]]+1
    levels=[]
    for depth in range(1,max(depths)+1):
        bodies=[b for b,d in enumerate(depths) if d==depth]
        levels.append((torch.tensor(bodies,device=device),torch.tensor([protocol.parents[b] for b in bodies],device=device)))
    return slots,levels

def fk(protocol,q,v=None):
    p=protocol
    if not hasattr(p,'_parallel_fk_plan'):p._parallel_fk_plan=prepare(p)
    slots,levels=p._parallel_fk_plan;B=len(q);N=p.model.nbody
    lp=p.body_pos[None].expand(B,-1,-1);lr=p.body_quat[None].expand(B,-1,-1)
    lv=q.new_zeros(B,N,3);lw=torch.zeros_like(lv)
    for bodies,types,qa,va,joints in slots:
        R=lr[:,bodies];P=lp[:,bodies];V=lv[:,bodies];W=lw[:,bodies]
        axis=qrot(R,p.joint_axis[joints]);delta=q[:,qa]-p.qzero[qa]
        sliding=types==2  # mjJNT_SLIDE
        off=axis*delta[...,None]
        rotated=qmul(R,qexp(p.joint_axis[joints]*delta[...,None]))
        old=qrot(R,p.joint_pos[joints]);new=qrot(rotated,p.joint_pos[joints])
        jointv=torch.zeros_like(delta) if v is None else v[:,va]
        Wnew=W+axis*jointv[...,None]
        hinge_p=P+old-new
        hinge_v=V+torch.cross(W,old,dim=-1)-torch.cross(Wnew,new,dim=-1)
        slide_v=V+torch.cross(W,off,dim=-1)+axis*jointv[...,None]
        mask=sliding[None,:,None]
        lp=lp.index_copy(1,bodies,torch.where(mask,P+off,hinge_p))
        lr=lr.index_copy(1,bodies,torch.where(mask,R,rotated))
        lv=lv.index_copy(1,bodies,torch.where(mask,slide_v,hinge_v))
        lw=lw.index_copy(1,bodies,torch.where(mask,W,Wnew))
    bp=q.new_zeros(B,N,3);br=q.new_zeros(B,N,4);br[:,:,0]=1
    bv=torch.zeros_like(bp);bw=torch.zeros_like(bp)
    for bodies,parents in levels:
        R=br[:,parents];off=qrot(R,lp[:,bodies])
        bp=bp.index_copy(1,bodies,bp[:,parents]+off)
        br=br.index_copy(1,bodies,qmul(R,lr[:,bodies]))
        bv=bv.index_copy(1,bodies,bv[:,parents]+torch.cross(bw[:,parents],off,dim=-1)+qrot(R,lv[:,bodies]))
        bw=bw.index_copy(1,bodies,bw[:,parents]+qrot(R,lw[:,bodies]))
    sid=torch.cat((p.palm_sites[:,None],p.tip_sites),1);body=p.site_body[sid]
    R=qmul(br[:,body],p.site_quat[sid]);off=qrot(br[:,body],p.site_pos[sid])
    position=bp[:,body]+off;velocity=bv[:,body]+torch.cross(bw[:,body],off,dim=-1)
    links=bp[:,p.link_bodies]+qrot(br[:,p.link_bodies],p.link_local)
    return position,R,velocity,bw[:,body],links
