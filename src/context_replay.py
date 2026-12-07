"""One global bounded measured buffer; contexts survive object redraws.

Each physical control step contributes exactly4096 columns. A row key routes
immutable object/activity context, never enters a neural network. Every sampled
history and future window checks context and reset boundaries explicitly.
"""
from collections import defaultdict,deque
import torch
from replay import VectorReplay

class ContextReplay(VectorReplay):
    def __init__(self,steps,envs):
        super().__init__(steps,envs)
        self.context=torch.full((steps,envs),-1,dtype=torch.long)
        self.chunks=defaultdict(deque)
        self.legal_cache={}
    def begin(self):
        i=self.written%self.steps;self.context[i].fill_(-1);self.done[i].fill_(True)
    def append_group(self,row,columns,s,n,raw,target,memory,reward,clock,done,sigma):
        i=self.written%self.steps;columns=columns.cpu()
        for name,value in [('state',s),('next_state',n),('raw',raw),('target',target),('reward',reward),('clock',clock),('done',done),('sigma',sigma)]:
            getattr(self,name)[i,columns]=value.detach().cpu()
        for k in self.memory:self.memory[k][i,columns]=memory[k].detach().cpu()
        self.context[i,columns]=row;self.chunks[row].append((self.written,columns.clone()))
    def finish(self):
        if bool((self.context[self.written%self.steps]<0).any()):raise RuntimeError('Incomplete physical vector step; refuse replay commit')
        self.written+=1;oldest=self.written-self.steps
        self.legal_cache.clear()
        for chunks in self.chunks.values():
            while chunks and chunks[0][0]<oldest:chunks.popleft()
    def context_boundary(self):
        if self.written:self.done[(self.written-1)%self.steps].fill_(True)
        self.legal_cache.clear()
    def weights(self,recent=None):
        lo=max(0,self.written-self.steps,self.written-recent if recent is not None else 0)
        return {row:sum(len(ids) for t,ids in chunks if t>=lo) for row,chunks in self.chunks.items() if any(t>=lo for t,ids in chunks)}
    def legal(self,row,horizon=1,past=0,recent=None,max_sigma=None):
        key=(row,horizon,past,recent,max_sigma)
        if key in self.legal_cache:return self.legal_cache[key]
        low=max(0,self.written-self.steps)+past
        if recent is not None:low=max(low,self.written-recent)
        chunks=[(t,ids) for t,ids in self.chunks[row] if low<=t<=self.written-horizon]
        if not chunks:
            empty=(torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long));self.legal_cache[key]=empty;return empty
        times=torch.cat([torch.full((len(ids),),t,dtype=torch.long) for t,ids in chunks]);envs=torch.cat([ids for t,ids in chunks])
        idx=(times[:,None]+torch.arange(-past,horizon))%self.steps
        valid=(self.context[idx,envs[:,None]]==row).all(-1)
        if idx.shape[1]>1:valid &= ~self.done[idx[:,:-1],envs[:,None]].any(-1)
        if max_sigma is not None:valid &= self.sigma[times%self.steps,envs]<=max_sigma
        legal=valid.nonzero().flatten()
        result=(times[legal],envs[legal]);self.legal_cache[key]=result;return result
    def sample_row(self,row,batch,horizon=1,past=0,recent=None,max_sigma=None,device='cuda'):
        times,envs=self.legal(row,horizon,past,recent,max_sigma)
        if not len(times):raise RuntimeError(f'No reset-free measured windows for context{row},H{horizon},past{past}')
        chosen=torch.randint(len(times),(batch,));t=times[chosen];env=envs[chosen]
        idx=(t[:,None]+torch.arange(horizon))%self.steps
        def take(x):return x[idx,env[:,None]].to(device)
        result={k:take(getattr(self,k)) for k in ['state','next_state','raw','target','reward','clock','done','sigma']}
        result['memory']={k:v[t%self.steps,env].to(device) for k,v in self.memory.items()}
        if past:
            ids=(t[:,None]+torch.arange(-past,1))%self.steps
            result['history_state']=self.state[ids,env[:,None]].to(device)
            result['history_action']=self.memory['action1'][ids,env[:,None]].to(device)
        return result

class ReplayView:
    def __init__(self,bank,row):self.bank=bank;self.row=row
    @property
    def written(self):return self.bank.written
    def sample(self,batch,H,past=0,recent=None,max_sigma=None,device='cuda'):
        return self.bank.sample_row(self.row,batch,H,past,recent,max_sigma,device)
