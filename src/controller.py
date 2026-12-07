"""Paper target composition, exact-Hz LPF and second-order wrist limiter.

The controller is called identically in physical collection and imagination.
Its memory is replayed alongside compact physical states, never learned by WM.
"""
import math
import torch
from paper_config import PAPER as C

class Controller:
    def __init__(self,lower,upper,hand_actions=28):
        self.lower=lower;self.upper=upper
        self.hand_actions=hand_actions;self.dt=1/C.control_hz
        self.mid=(lower+upper)/2;self.half=(upper-lower)/2
        finger=torch.ones(2,hand_actions,device=lower.device,dtype=torch.bool);finger[:,:6]=False
        self.fingers=finger;self.wrists=~finger
        self.speed_limits=lower.new_tensor([C.wrist_vmax,C.wrist_wmax])
        self.alpha=torch.where(finger,lower.new_tensor(1-math.exp(-2*math.pi*C.finger_lpf_hz*self.dt)),lower.new_tensor(1-math.exp(-2*math.pi*C.wrist_lpf_hz*self.dt)))
    def normalize(self,target):return ((target-self.mid)/self.half).clamp(-1+1e-6,1-1e-6)
    def initialize(self,reference):
        action=self.normalize(reference)
        return {'target':reference.clone(),'velocity':torch.zeros_like(reference),'action1':action.clone(),'action2':action.clone()}
    def step(self,reference,residual,memory):
        normalized=torch.tanh(torch.atanh(self.normalize(reference))+residual)
        raw=self.mid+self.half*normalized
        desired=memory['target']+self.alpha*(raw-memory['target'])
        # Vector bounds apply per hand in translation and rotation, rather
        # than separately giving each coordinate the whole velocity budget.
        chunks=[];speeds=[]
        for sl,vmax,amax in [(slice(0,3),C.wrist_vmax,C.wrist_amax),(slice(3,6),C.wrist_wmax,C.wrist_alphamax)]:
            error=desired[...,sl]-memory['target'][...,sl]
            distance=error.norm(dim=-1,keepdim=True).clamp_min(1e-8)
            stop_speed=torch.sqrt(2*amax*distance)
            speed=torch.minimum(stop_speed,self.speed_limits[sl.start//3])
            vdes=error/distance*torch.minimum(speed,distance/self.dt)
            dv=vdes-memory['velocity'][...,sl]
            dv=dv*torch.clamp(amax*self.dt/dv.norm(dim=-1,keepdim=True).clamp_min(1e-8),max=1.)
            v=memory['velocity'][...,sl]+dv
            chunks.append(memory['target'][...,sl]+self.dt*v);speeds.append(v)
        target=torch.cat((*chunks,desired[...,6:]),-1).clamp(self.lower,self.upper)
        velocity=torch.cat((*speeds,(target[...,6:]-memory['target'][...,6:])/self.dt),-1)
        executed=self.normalize(target)
        return target,{'target':target,'velocity':velocity,'action1':executed,'action2':memory['action1']}
