"""Full-start native MuJoCo reference/EMA execution, with no early termination."""
from pathlib import Path
import argparse,sys,json,time
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'src'))
import torch,numpy as np,mujoco
from protocol import Protocol
from networks import SharedHandActor
from rewards import reward
from math3d import qrot,qconj,qangle

def execute(p,actor=None):
    m=p.model;d=mujoco.MjData(m)
    first=p.initial_state(torch.zeros(1,dtype=torch.long,device=p.lower.device))
    d.qpos[:56]=first[0,:56].cpu();d.qpos[56:]=first[0,112:119].cpu()
    d.qvel[:56]=first[0,56:112].cpu();d.qvel[56:59]=first[0,119:122].cpu()
    d.qvel[59:62]=qrot(qconj(first[:,115:119]),first[:,122:125])[0].cpu()
    mujoco.mj_forward(m,d)
    def state():
        qp=torch.as_tensor(d.qpos,dtype=torch.float32,device=p.lower.device)[None]
        qv=torch.as_tensor(d.qvel,dtype=torch.float32,device=p.lower.device)[None]
        return torch.cat((qp[:,:56],qv[:,:56],qp[:,56:],qv[:,56:59],qrot(qp[:,59:63],qv[:,59:62])),-1).clone()
    memory=p.controller.initialize(p.ref_qpos[:1].reshape(1,2,28))
    history=p.hand_frame(state(),memory['action1'])[:,:,None].repeat(1,1,10,1)
    states=[];targets=[];raws=[];rewards=[];poserrors=[];roterrors=[];tiperrors=[];keyerrors=[]
    fingers=('thumb','index','middle','ring','pinky')
    mano_names=sorted(f+'_'+j for f in fingers for j in ['proximal','intermediate','distal','tip'])
    key_bodies=[];key_columns=[]
    for side in ('right','left'):
        ids=[];columns=[]
        for finger in fingers:
            for part in ('proximal','distal'):
                body=(finger+'_MC' if finger=='thumb' else finger+'_MCP_VL') if part=='proximal' else finger+'_DP'
                ids.append(m.body(side+'_'+body).id);columns.append(mano_names.index(finger+'_'+part))
        key_bodies.append(ids);key_columns.append(columns)
    begin=time.perf_counter()
    with torch.inference_mode():
        for t in range(p.frames):
            s=state();clock=torch.tensor([t],device=p.lower.device);old=memory
            if actor is None:raw=torch.zeros(1,2,28,device=p.lower.device)
            else:
                with torch.autocast('cuda',dtype=torch.bfloat16):raw=actor(p.actor_observation(s,clock,history))
            target,memory=p.controller.step(p.ref_qpos[t:t+1].reshape(1,2,28),raw,memory)
            d.ctrl[:]=target.flatten(1)[0,p.act_qindex].cpu().numpy()
            for _ in range(4):mujoco.mj_step(m,d)
            mujoco.mj_kinematics(m,d)
            n=state();r,_=reward(p,s,n,clock,old,memory)
            tips=p.kinematics(n)[0][:,:,1:]
            states.append(n[0].cpu().numpy());targets.append(target[0].cpu().numpy());raws.append(raw[0].cpu().numpy());rewards.append(float(r))
            poserrors.append(float((n[:,112:115]-p.ref_object_pos[t]).norm(dim=-1)))
            roterrors.append(float(qangle(n[:,115:119],p.ref_object_quat[t])))
            tiperrors.append((tips-p.ref_mano_tips[t:t+1]).norm(dim=-1).mean(-1)[0].cpu().numpy())
            keys=np.asarray([d.xpos[ids] for ids in key_bodies])
            reference=np.asarray([p.ref_mano_joints[t,h,cols].cpu().numpy() for h,cols in enumerate(key_columns)])
            keyerrors.append(np.linalg.norm(keys-reference,axis=-1).mean(-1))
            history=torch.cat((history[:,:,1:],p.hand_frame(n,memory['action1'])[:,:,None]),2)
    states=np.asarray(states);target=np.asarray(targets);skip=min(15,len(states)-1)
    meanp=float(np.mean(poserrors[skip:]));meanr=float(np.mean(roterrors[skip:]));meantip=np.mean(np.asarray(tiperrors)[skip:],0)
    rate=np.diff(target,axis=0);jerk=np.diff(target,n=2,axis=0)
    meankey=np.mean(np.asarray(keyerrors),0)
    # PDF D.1.2 explicitly puts the 15-step grace on object errors; hand
    # means are measured on the whole clip. Native FDR Sharpa body matching
    # is explicit here rather than inferred from our 17 WM sample points.
    handtip=np.mean(np.asarray(tiperrors),0)
    active=p.ref_active.detach().cpu().numpy().astype(bool)
    success=bool(meanp<=.03 and meanr<=np.pi/6 and np.all(handtip[active]<=.06) and np.all(meankey[active]<=.08))
    metrics={'frames':p.frames,'elapsed_seconds':time.perf_counter()-begin,'object_position_mean_m':meanp,'object_rotation_mean_deg':float(np.degrees(meanr)),
             'fingertip_mean_m_per_hand':meantip.tolist(),'mean_target_rate_rad_or_m_per_step':float(np.abs(rate).mean()),
             'mean_target_second_difference':float(np.abs(jerk).mean()),'partial_object_tip_criteria_passed':bool(meanp<=.03 and meanr<=np.pi/6 and np.all(meantip[active]<=.06)),
             'episode_return':float(np.sum(rewards)),'normalized_return':float(np.sum(rewards)/(8.2*p.frames/60)),
             'hand_keypoint_mean_m_per_hand':meankey.tolist(),'full_clip_tip_mean_m_per_hand':handtip.tolist(),
             'SRMT_reimplemented':success,'active_hands':active.tolist(),'keypoint_mapping':'FDR Sharpa proximal/distal body mapping, 10 points per hand; author code unavailable',
             'no_early_termination':True,'no_external_object_force':True,'state_and_geometry':'original public Sharpa/FDR scene, shared target controller'}
    return {'states':states,'targets':target,'residual':np.asarray(raws),'reward':np.asarray(rewards),'object_position_error':np.asarray(poserrors),'object_rotation_error':np.asarray(roterrors)},metrics

def main():
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--checkpoint',type=Path);args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);p=Protocol(args.data,'cuda');torch.set_num_threads(2)
    baseline,bm=execute(p);np.savez_compressed(args.out/'reference_physics.npz',**baseline);report={'reference_physics':bm}
    if args.checkpoint:
        c=torch.load(args.checkpoint,map_location='cpu',weights_only=False);actor=SharedHandActor(p).cuda().eval()
        actor.load_state_dict(c['ema'],strict=False)
        run,metrics=execute(p,actor);np.savez_compressed(args.out/'ema_physics.npz',**run)
        report.update(ema_policy=metrics,checkpoint_counts=c['counts'],checkpoint=str(args.checkpoint))
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
