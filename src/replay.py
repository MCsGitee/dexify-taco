"""Exact-capacity continuous vector replay on CPU; no windows cross resets."""
import torch

class VectorReplay:
    def __init__(self,steps,envs,state_dim=125,device='cpu'):
        self.steps=steps;self.envs=envs;self.written=0;self.device=device
        self.state=torch.empty(steps,envs,state_dim,dtype=torch.float32,device=device)
        self.next_state=torch.empty_like(self.state)
        self.raw=torch.empty(steps,envs,2,28,dtype=torch.float32,device=device)
        self.target=torch.empty_like(self.raw)
        self.memory={k:torch.empty_like(self.raw) for k in ['target','velocity','action1','action2']}
        self.reward=torch.empty(steps,envs,dtype=torch.float32,device=device)
        self.clock=torch.empty(steps,envs,dtype=torch.long,device=device)
        self.done=torch.ones(steps,envs,dtype=torch.bool,device=device)
        self.sigma=torch.empty(steps,envs,device=device)
    def append(self,s,n,raw,target,memory,reward,clock,done,sigma):
        i=self.written%self.steps
        for dst,value in [(self.state,s),(self.next_state,n),(self.raw,raw),(self.target,target),(self.reward,reward),(self.clock,clock),(self.done,done),(self.sigma,sigma)]:
            dst[i].copy_(value.detach().to(self.device))
        for k in self.memory:self.memory[k][i].copy_(memory[k].detach().to(self.device))
        self.written+=1
    def sample(self,batch,horizon=1,past=0,recent=None,max_sigma=None,device='cuda'):
        oldest=max(0,self.written-self.steps)
        lo=max(oldest+past,self.written-recent if recent is not None else oldest+past)
        hi=self.written-horizon+1
        if hi<=lo:raise RuntimeError('Not enough continuous measured frames for replay sampling')
        collected=[];need=batch
        for attempt in range(100):
            n=max(need*2,128)
            t=torch.randint(lo,hi,(n,));env=torch.randint(self.envs,(n,))
            offsets=torch.arange(-past,horizon)
            idx=(t[:,None]+offsets)%self.steps
            # A terminal transition may end the requested window, but cannot
            # occur in its interior or history.
            valid=~self.done[idx[:,:-1],env[:,None]].any(-1) if idx.shape[1]>1 else torch.ones(n,dtype=torch.bool)
            if max_sigma is not None:valid &= self.sigma[t%self.steps,env]<=max_sigma
            selected=valid.nonzero().flatten()[:need]
            if len(selected):collected.append((t[selected],env[selected]));need-=len(selected)
            if need==0:break
        if need:raise RuntimeError(f'Insufficient legal replay windows; missing {need}/{batch}, horizon={horizon}, past={past}. Inspect terminations, do not silently cross resets.')
        t=torch.cat([x[0] for x in collected]);env=torch.cat([x[1] for x in collected])
        idx=(t[:,None]+torch.arange(horizon))%self.steps
        def take(x):return x[idx,env[:,None]].to(device)
        result={k:take(getattr(self,k)) for k in ['state','next_state','raw','target','reward','clock','done','sigma']}
        result['memory']={k:v[t%self.steps,env].to(device) for k,v in self.memory.items()}
        if past:
            history_idx=(t[:,None]+torch.arange(-past,1))%self.steps
            result['history_state']=self.state[history_idx,env[:,None]].to(device)
            result['history_action']=self.memory['action1'][history_idx,env[:,None]].to(device)
        return result
