"""MuJoCo-Warp real physics; Torch controller shared with model imagination."""
import time
from pathlib import Path
import mujoco
import torch
import warp as wp
import mujoco_warp as mw
from paper_config import PAPER as C
from math3d import qrot,qconj
from physics_capacity import configure_epa_workspace,CONTACTS_PER_WORLD,CONSTRAINTS_PER_WORLD,PhysicsOverflow

class WarpEnvironment:
    def __init__(self,protocol,num_envs=4096):
        self.protocol=protocol;self.num_envs=num_envs;self.device=protocol.lower.device
        self.capacity=configure_epa_workspace();self.failure_directory=None
        wp.init();wp.set_device(str(self.device));self.model=self.create_model(protocol)
        # Numerical arena capacity is an implementation resource limit, not
        # a paper hyperparameter. Never train on a truncated constraint set.
        self.data=mw.make_data(protocol.model,nworld=num_envs,nconmax=CONTACTS_PER_WORLD,njmax=CONSTRAINTS_PER_WORLD)
        self.qpos=wp.to_torch(self.data.qpos);self.qvel=wp.to_torch(self.data.qvel)
        self.ctrl=wp.to_torch(self.data.ctrl)
        self.clock=torch.zeros(num_envs,device=self.device,dtype=torch.long)
        self.memory=protocol.controller.initialize(protocol.ref_qpos[self.clock].reshape(-1,2,28))
        self.noise=torch.zeros(num_envs,2,28,device=self.device)
        blocks=torch.arange(num_envs,device=self.device)*4//num_envs
        self.sigma=torch.tensor(C.noise_levels,device=self.device)[blocks]
        self.capture=None
        self.reset(torch.arange(num_envs,device=self.device),torch.zeros_like(self.clock))
        self.compile_capture()
        self.reset(torch.arange(num_envs,device=self.device),torch.zeros_like(self.clock))
    def create_model(self,protocol):return mw.put_model(protocol.model)
    def check_overflow(self,phase,raw=None,target=None,before_qpos=None,before_qvel=None):
        if not hasattr(self.data,'overflow'):
            raise RuntimeError('MuJoCo-Warp missing overflow flags; cannot validate real transitions')
        flags=wp.to_torch(self.data.overflow)
        failed=(flags!=0).nonzero().flatten()
        if not len(failed):return
        from mujoco_warp._src.types import OverflowType
        codes=flags[failed].detach().cpu().tolist();bits=0
        for value in codes:bits|=int(value)
        labels=[kind.name for kind in OverflowType if kind.value and bits & int(kind.value)]
        diagnostic=None
        if self.failure_directory is not None:
            directory=Path(self.failure_directory);directory.mkdir(parents=True,exist_ok=True)
            diagnostic=directory/('overflow_'+str(time.time_ns())+'.pt')
            ids=failed[:32]
            select=lambda x:x[ids].detach().cpu().clone() if x is not None else None
            payload={'phase':phase,'capacity':self.capacity,'failed_worlds_total':len(failed),
                     'world_indices':ids.cpu(),'overflow_codes':select(flags),'overflow_names':labels,
                     'before_qpos':select(before_qpos),'before_qvel':select(before_qvel),
                     'after_qpos':select(self.qpos),'after_qvel':select(self.qvel),
                     'clock':select(self.clock),'raw_action':select(raw),'executed_target':select(target),
                     'noise':select(self.noise),'memory':{k:select(v) for k,v in self.memory.items()},
                     'clip_ids':select(getattr(self,'clip_ids',None)),
                     'reference_folder':str(getattr(self.protocol,'folder','see run object allocation')),
                     'object_context':getattr(self,'failure_context',{}),
                     'replay_eligible':False}
            torch.save(payload,diagnostic)
        raise PhysicsOverflow('MuJoCo-Warp overflow '+','.join(labels)+'; codes='+str(sorted(set(codes)))+
                              '; failed_worlds='+str(len(failed))+'; rejecting entire vector transition group='+
                              str(self.num_envs)+'; diagnostic='+str(diagnostic),self.num_envs)
    def state(self):
        # MuJoCo's free-joint angular qvel is body-local; expose world angular
        # velocity to the learned physical state and reward, explicitly.
        q=self.qpos.float();v=self.qvel.float()
        return torch.cat((q[:,:56],v[:,:56],q[:,56:59],q[:,59:63],v[:,56:59],qrot(q[:,59:63],v[:,59:62])),-1).clone()
    def reset(self,indices,frames):
        p=self.protocol;frames=frames.clamp(0,p.frames-1)
        state=p.initial_state(frames)
        self.qpos[indices,:56]=state[:,:56];self.qpos[indices,56:]=state[:,112:119]
        self.qvel[indices,:56]=state[:,56:112]
        self.qvel[indices,56:59]=state[:,119:122]
        self.qvel[indices,59:62]=qrot(qconj(state[:,115:119]),state[:,122:125])
        for n in ['qacc_warmstart','qacc','qfrc_applied','xfrc_applied']:
            if hasattr(self.data,n):wp.to_torch(getattr(self.data,n))[indices]=0
        if hasattr(self.data,'time'):wp.to_torch(self.data.time)[indices]=frames.float()/60
        self.clock[indices]=frames
        mem=p.controller.initialize(p.ref_qpos[frames].reshape(-1,2,28))
        for k in self.memory:self.memory[k][indices]=mem[k]
        self.ctrl[indices]=mem['target'].flatten(1)[:,p.act_qindex]
        self.noise[indices]=torch.randn_like(self.noise[indices])
        # step() starts with a complete forward pass. Re-running forward on
        # EVERY partial reset wastes all worlds' solver work and is not
        # needed for state(), which reads only qpos/qvel. Tensor writes and
        # Warp work are synchronized at the integration boundary below.
        return self.state()
    def compile_capture(self):
        # All control inputs live in persistent data arrays. Only integrate
        # four substeps in the graph; policy and reference clocks stay outside.
        torch.cuda.synchronize(self.device)
        for _ in range(2):
            for _ in range(4):mw.step(self.model,self.data)
        wp.synchronize()
        self.check_overflow('capture_warmup')
        with wp.ScopedCapture() as cap:
            for _ in range(4):mw.step(self.model,self.data)
        self.capture=cap.graph
    def step(self,residual,explore=True):
        p=self.protocol
        raw=residual
        if explore:
            self.noise=C.noise_rho*self.noise+(1-C.noise_rho**2)**.5*torch.randn_like(self.noise)
            scale=torch.ones_like(self.noise);scale[...,6:]=C.finger_noise_scale
            raw=raw+self.sigma[:,None,None]*self.noise*scale
        raw=raw*p.ref_active[None,:,None]
        target,next_memory=p.controller.step(p.ref_qpos[self.clock].reshape(-1,2,28),raw,self.memory)
        before_qpos=self.qpos.clone() if self.failure_directory is not None else None
        before_qvel=self.qvel.clone() if self.failure_directory is not None else None
        self.ctrl[:]=target.flatten(1)[:,p.act_qindex]
        torch.cuda.synchronize(self.device) # Torch ctrl/reset writes precede Warp integration
        if self.capture is None:
            for _ in range(4):mw.step(self.model,self.data)
        else:wp.capture_launch(self.capture)
        wp.synchronize()
        self.check_overflow('control_step',raw,target,before_qpos,before_qvel)
        self.memory=next_memory
        state=self.state();before=self.clock.clone();self.clock=(self.clock+1).clamp(max=p.frames-1)
        if not torch.isfinite(state).all():raise FloatingPointError('Nonfinite real MuJoCo-Warp transition')
        return state,raw,target,before
