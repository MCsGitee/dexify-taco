"""Experimental H24 forward/backward graph with explicit external noise.

Not a training default. Static route shapes must match; every mutable route
tensor is copied before replay. No RNG operation occurs inside capture.
"""
import torch
from packed_protocol import world_forward
from packed_reward import reward,termination
from paper_config import PAPER as C

def widths(p):
    w=p.lower.new_zeros(97);w[:22]=.01;w[22:44]=.5;w[88:91]=.05;w[94:97]=.2;return w

def draw_noise(p,B,H,T=10):
    # Separate calls match eager per-step CUDA Philox reservation sizes.
    w=widths(p)
    history=(2*torch.rand(B*T,2,97,device=w.device)-1)*w
    future=torch.stack([(2*torch.rand(B,2,97,device=w.device)-1)*w for _ in range(H)])
    return history,future

def rollout_backward(t,p,initial,clock,memory,history,noise,actor_fn=None,parameters=None):
    state=initial;kin=p.kinematics(state);geometry=p.geometry(state,kin,True)
    ret=0.;alive=state.new_ones(len(state));states=[];clocks=[];rewards=[];dones=[]
    for step in range(t.H):
        states.append(state.detach());clocks.append(clock)
        with t.amp():raw=(t.actor if actor_fn is None else actor_fn)(p.actor_observation(state,clock,history,kin,geometry))
        target,new=p.controller.step(p.ref_qpos[clock].reshape(-1,2,28),raw,memory)
        with t.amp():nxt=world_forward(t.world,p,state,target,kin,geometry)
        nk=p.kinematics(nxt);ng=p.geometry(nxt,nk,True)
        r=reward(p,nxt,clock,memory,new,nk,ng);d=termination(p,nxt,clock,nk)
        ret=ret+C.gamma**step*alive*r;alive=alive*(1-d);rewards.append(r.detach());dones.append(d.detach())
        state=nxt;clock=p.advance(clock);memory=new;kin=nk;geometry=ng
        frame=p.hand_frame(state,memory['action1'],kin)+noise[step]
        history=torch.cat((history[:,:,1:],frame[:,:,None]),2)
    end=p.critic_observation(state,clock,kin,geometry)
    with t.amp():last=t.critic(end);value=t.limit_value(last)
    loss=-(ret+C.gamma**t.H*alive*value).mean()
    parameters=tuple(x for x in t.actor.parameters() if x.requires_grad) if parameters is None else parameters
    gradients=torch.autograd.grad(loss*len(initial)/t.actor_starts,parameters)
    return (loss,torch.stack(states),torch.stack(clocks),torch.stack(rewards),torch.stack(dones),last.detach()),gradients

class ActorGraph:
    def __init__(self,t,b,lo,hi,padding=None):
        self.t=t;self.p=t.bind_packed(b['contexts'][lo:hi],b['clock'][lo:hi,0]);p=self.p
        self.contexts=b['contexts'][lo:hi].copy();self.route=p.route;self.B=hi-lo
        self.padding=padding
        if padding is not None:
            if self.route.max_worlds>padding:raise ValueError('Route exceeds graph padding bucket')
            self.route.max_worlds=padding;self.route.indices={}
        for P in [46,370]:p.route_indices(P)
        self.state=b['state'][lo:hi,0].detach().clone();self.clock=b['clock'][lo:hi,0].clone()
        self.memory={k:v[lo:hi].clone() for k,v in b['memory'].items()}
        hs=b['history_state'][lo:hi];ha=b['history_action'][lo:hi];B,T=hs.shape[:2]
        hnoise,n=draw_noise(p,B,t.H,T)
        self.history=p.hand_frame(hs.reshape(-1,125),ha.reshape(-1,2,28)).add(hnoise).reshape(B,T,2,97).transpose(1,2).detach().contiguous()
        self.noise=n;self.codes=t._frozen_object_codes.detach().clone();p._object_codes=self.codes
        self.parameters=[x for x in t.actor.parameters() if x.requires_grad]
        current=torch.cuda.current_stream();stream=getattr(t,'neural_capture_stream',None)
        if stream is None:stream=torch.cuda.Stream(device=current.device,priority=0)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            # PyTorch2.7 retains the stream on AccumulateGrad nodes. Graph
            # leaves must not share stale default-stream autograd nodes from
            # eager/BC training. Functional copies keep optimizer ownership
            # on original parameters; only values are copied into the graph.
            self.functional_parameters={name:x.detach().clone().requires_grad_(True) for name,x in t.actor.named_parameters() if x.requires_grad}
            def call_actor(obs):return torch.func.functional_call(t.actor,self.functional_parameters,(obs,))
            def execute():return rollout_backward(t,p,self.state,self.clock,self.memory,self.history,self.noise,call_actor,tuple(self.functional_parameters.values()))
            for _ in range(2):execute()
        current.wait_stream(stream);torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(self.graph,stream=stream,pool=getattr(t,'neural_graph_pool',None)):self.outputs,self.gradients=execute()

    def replay(self,b,lo,hi,noise_pair=None):
        if hi-lo!=self.B:raise ValueError('Graph batch shape mismatch')
        p=self.p;route=p.make_route(b['contexts'][lo:hi],b['clock'][lo:hi,0])
        if self.padding is not None:
            if route.max_worlds>self.padding:raise ValueError('Route exceeds graph padding bucket')
            route.max_worlds=self.padding
        if route.max_worlds!=self.route.max_worlds:raise ValueError('Route padding changed: use another graph bucket or eager path')
        p.use_route(route)
        for P in [46,370]:p.route_indices(P)
        for name in ['asset_ids','clip_ids']:getattr(self.route,name).copy_(getattr(route,name))
        for P in [46,370]:self.route.indices[P].copy_(route.indices[P])
        self.contexts=b['contexts'][lo:hi].copy();p.use_route(self.route);p._object_codes=self.codes
        self.state.copy_(b['state'][lo:hi,0]);self.clock.copy_(b['clock'][lo:hi,0])
        for k,v in self.memory.items():v.copy_(b['memory'][k][lo:hi])
        hs=b['history_state'][lo:hi];ha=b['history_action'][lo:hi];B,T=hs.shape[:2]
        hnoise,future=draw_noise(p,B,self.t.H,T) if noise_pair is None else noise_pair
        h=p.hand_frame(hs.reshape(-1,125),ha.reshape(-1,2,28)).add(hnoise).reshape(B,T,2,97).transpose(1,2)
        self.history.copy_(h);self.noise.copy_(future);self.codes.copy_(self.t._frozen_object_codes)
        with torch.no_grad():
            for name,x in self.t.actor.named_parameters():
                if name in self.functional_parameters:self.functional_parameters[name].copy_(x)
        self.graph.replay()
        return self.outputs
