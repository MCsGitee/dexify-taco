"""H8 WM update graph: fresh differentiable object code EVERY replay."""
import torch
from torch import nn
from packed_protocol import world_forward
from optimization_profile import wm_loss

class WorldLoss(nn.Module):
    def __init__(self,trainer):super().__init__();self.world=trainer.world;self.p=trainer.packed;self.profile=trainer.optimization
    def forward(self,state,target,measured):
        self.p.bind_codes(self.world.object_code)
        pred=state;loss=0.
        for t in range(8):
            kin=self.p.kinematics(pred);geometry=self.p.geometry(pred,kin)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=world_forward(self.world,self.p,pred,target[:,t],kin,geometry)
            loss=loss+wm_loss(self.p,pred,measured[:,t],self.profile)/(8 if self.profile.time_reduction=='mean' else 1)
        return loss

class WorldGraph:
    def __init__(self,t,b,padding=64):
        self.t=t;self.p=t.bind_packed(b['contexts'],b['clock'][:,0]);p=self.p
        self.route=p.route;self.padding=padding
        if self.route.max_worlds>padding:raise ValueError('WM route exceeds fixed graph bucket')
        self.route.max_worlds=padding;self.route.indices={};p.route_indices(46)
        self.state=b['state'][:,0].detach().clone();self.target=b['target'].detach().clone();self.measured=b['next_state'].detach().clone()
        self.module=WorldLoss(t);self.originals={n:x for n,x in self.module.named_parameters() if x.requires_grad}
        current=torch.cuda.current_stream();stream=getattr(t,'neural_capture_stream',None)
        if stream is None:stream=torch.cuda.Stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            self.parameters={n:x.detach().clone().requires_grad_(True) for n,x in self.originals.items()}
            def execute():
                loss=torch.func.functional_call(self.module,self.parameters,(self.state,self.target,self.measured))
                gradients=torch.autograd.grad(loss,tuple(self.parameters.values()))
                return loss,gradients
            for _ in range(3):execute()
        current.wait_stream(stream);torch.cuda.synchronize();self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(self.graph,stream=stream,pool=getattr(t,'neural_graph_pool',None)):self.loss,self.gradients=execute()

    def replay(self,b):
        p=self.p;route=p.make_route(b['contexts'],b['clock'][:,0])
        if route.max_worlds>self.padding or len(b['state'])!=len(self.state):raise ValueError('WM route bucket shape changed')
        route.max_worlds=self.padding;p.use_route(route);index=p.route_indices(46)
        self.route.asset_ids.copy_(route.asset_ids);self.route.clip_ids.copy_(route.clip_ids);self.route.indices[46].copy_(index)
        p.use_route(self.route);self.state.copy_(b['state'][:,0]);self.target.copy_(b['target']);self.measured.copy_(b['next_state'])
        with torch.no_grad():
            for n,x in self.originals.items():self.parameters[n].copy_(x)
        self.graph.replay()
        return self.loss,self.gradients

    def copy_gradients(self):
        for original,grad in zip(self.originals.values(),self.gradients):
            if original.grad is None:original.grad=grad.clone()
            else:original.grad.copy_(grad)
