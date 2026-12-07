"""Execution-only H24 rollout. Historical TD paths never enter Actor graph."""
import numpy as np
import torch
from torch.profiler import record_function as span
from paper_config import PAPER as C
from packed_protocol import world_forward
from packed_reward import reward,termination
from returns import gae

def historical_targets(trainer,states,clocks,contexts,rewards,dones,last_value):
    p=trainer.packed;original_route=p.route;H=len(states);B=len(states[0])
    # Time-major order is shared by flattened observations and GAE targets.
    # Rebind explicit contexts+each step's clock, never use final route.
    try:
        with torch.no_grad(),span('exec/critic_historical'):
            clock=torch.stack(clocks).flatten();ctx=np.tile(np.asarray(contexts),H)
            flat=torch.stack(states).reshape(-1,125)
            chunk=getattr(trainer,'historical_chunk_steps',H)*B
            observation=flat.new_empty((H*B,p.critic_dim)) if chunk<H*B else None
            for lo in range(0,H*B,chunk):
                hi=min(lo+chunk,H*B);trainer.bind_packed(ctx[lo:hi],clock[lo:hi])
                part=p.critic_observation(flat[lo:hi],clock[lo:hi])
                if observation is None:observation=part
                else:observation[lo:hi].copy_(part)
            assert not observation.requires_grad
            with trainer.amp():values=trainer.critic(observation).reshape(H,B)
            targets=trainer.limit_value(gae(values,last_value.detach(),torch.stack(rewards),torch.stack(dones)))
            assert not targets.requires_grad
            return observation,targets.flatten()
    finally:p.use_route(original_route)

def actor_micro(trainer,b,lo,hi):
    p=trainer.bind_packed(b['contexts'][lo:hi],b['clock'][lo:hi,0])
    # Frozen WM codes are refreshed once per Actor update, after WM Adam.
    if trainer._frozen_object_codes is None:raise RuntimeError('Actor frozen-code cache missing')
    p._object_codes=trainer._frozen_object_codes
    state=b['state'][lo:hi,0].detach();clock=b['clock'][lo:hi,0]
    memory={k:v[lo:hi].clone() for k,v in b['memory'].items()}
    histstate=b['history_state'][lo:hi];hista=b['history_action'][lo:hi];B,T=histstate.shape[:2]
    history=p.noisy_hand_frame(histstate.reshape(-1,125),hista.reshape(-1,2,28)).reshape(B,T,2,97).transpose(1,2).detach()
    kin=p.kinematics(state);geometry=p.geometry(state,kin,True)
    ret=0.;alive=state.new_ones(B);states=[];clocks=[];rewards=[];dones=[]
    with span('exec/actor_rollout'):
        for t in range(trainer.H):
            states.append(state.detach());clocks.append(clock.detach())
            with trainer.amp():raw=trainer.actor(p.actor_observation(state,clock,history,kin,geometry))
            target,new=p.controller.step(p.ref_qpos[clock].reshape(-1,2,28),raw,memory)
            with trainer.amp():nxt=world_forward(trainer.world,p,state,target,kin,geometry)
            nextkin=p.kinematics(nxt);nextgeometry=p.geometry(nxt,nextkin,True)
            r=reward(p,nxt,clock,memory,new,nextkin,nextgeometry);d=termination(p,nxt,clock,nextkin)
            rewards.append(r.detach());dones.append(d.detach())
            ret=ret+C.gamma**t*alive*r;alive=alive*(1-d)
            state=nxt;kin=nextkin;geometry=nextgeometry;memory=new;clock=p.advance(clock)
            # Eager path retains the original RNG calls/distribution/order.
            history=torch.cat((history[:,:,1:],p.noisy_hand_frame(state,memory['action1'],kin=kin)[:,:,None]),2)
    with span('exec/critic_terminal_differentiable'):
        end=p.critic_observation(state,clock,kin,geometry)
        with trainer.amp():raw_value=trainer.critic(end);value=trainer.limit_value(raw_value)
        if torch.is_grad_enabled() and not value.requires_grad:raise RuntimeError('Terminal Actor gradient detached')
        loss=-(ret+C.gamma**trainer.H*alive*value).mean()
    if not torch.isfinite(loss):raise FloatingPointError('Actor loss nonfinite')
    with span('exec/actor_backward'):(loss*B/trainer.actor_starts).backward()
    data=historical_targets(trainer,states,clocks,b['contexts'][lo:hi],rewards,dones,raw_value)
    return float(loss.detach())*B/trainer.actor_starts,data
