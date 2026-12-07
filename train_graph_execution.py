"""Parity-checked Actor graph path; fixed paper budgets, no formal autostart."""
from pathlib import Path
import sys,time,json,argparse,traceback,shutil
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import torch
from torch.profiler import record_function as span
from train_execution import ExecutionTrainer
from graphed_actor import ActorGraph
from execution_actor import historical_targets
from optimization_profile import PROFILES
from paper_config import PAPER as C

class GraphExecutionTrainer(ExecutionTrainer):
    def __init__(self,args):
        # WM updates finish before Actor rollout. Captured outputs are consumed
        # before the next graph phase; shared pool is strictly sequential.
        self.neural_graph_pool=torch.cuda.graph_pool_handle() if getattr(args,'shared_neural_pool',False) else None
        self.neural_capture_stream=torch.cuda.Stream() if self.neural_graph_pool is not None else None
        self.historical_chunk_steps=getattr(args,'historical_chunk_steps',24)
        self._actor_graph=None;self.graph_stats={'builds':0,'replays':0,'eager_route_overflow':0,'capture_seconds':0.}
        self.graph_padding=getattr(args,'graph_padding',32)
        self.world_graph_enabled=getattr(args,'world_graph',False)
        self.world_graph_padding=getattr(args,'world_graph_padding',128)
        self._world_graph=None;self.world_graph_stats={'builds':0,'replays':0,'eager_route_overflow':0,'capture_seconds':0.}
        super().__init__(args)
        count=getattr(args,'native_streams',0)
        self.native_streams=[torch.cuda.Stream() for _ in range(count)] if count else None
        self.shared_native_stream=count>0
        if getattr(args,'alias_reference_buffers',False):
            from reference_storage import alias_references
            self.reference_storage_stats=alias_references(self);torch.cuda.empty_cache()
            self.emit('immutable_reference_storage_shared',**self.reference_storage_stats)
        contract=json.loads((self.out/'contract.json').read_text())
        contract['execution_only'].update(neural_graph_capture=True,world_graph_enabled=self.world_graph_enabled,
             world_graph_padding=self.world_graph_padding,actor_graph_padding=self.graph_padding,native_streams=count,
             shared_neural_pool=self.neural_graph_pool is not None,historical_chunk_steps=self.historical_chunk_steps,
             immutable_reference_storage_shared=getattr(args,'alias_reference_buffers',False),
             vectorized_support=getattr(args,'vectorized_support',False),release_critic_sources=getattr(args,'release_critic_sources',False))
        (self.out/'contract.json').write_text(json.dumps(contract,indent=2));shutil.copyfile(__file__,self.out/'source/train_graph_execution.py')
    def emit(self,kind,**fields):
        fields.update(actor_graph_stats=dict(self.graph_stats),world_graph_stats=dict(self.world_graph_stats),world_graph_enabled=self.world_graph_enabled)
        return super().emit(kind,**fields)
    def redraw(self,allocation=None):
        super().redraw(allocation)
        if getattr(self.args,'vectorized_support',False):
            from vectorized_support import enable
            enable(self.groups)
    def collect(self,steps):
        # PyTorch's unused general cache can starve Warp's independent CUDA
        # allocator after neural graph replay. Release only idle allocations;
        # graph-private pools, live tensors and all training budgets survive.
        if self._actor_graph is not None or self._world_graph is not None:
            free,_=torch.cuda.mem_get_info()
            if free<4*1024**3:
                begin=time.perf_counter();torch.cuda.empty_cache()
                self.timing['allocator_handoff']=self.timing.get('allocator_handoff',0.)+time.perf_counter()-begin
                self.timing['allocator_handoff_count']=self.timing.get('allocator_handoff_count',0)+1
        return super().collect(steps)
    def fit_combined(self,datasets):
        if not getattr(self.args,'release_critic_sources',False):return super().fit_combined(datasets)
        # Same ordered examples and exactly5x4 updates. The caller consumes
        # this list once; release source tensors after packing, before fit.
        x=torch.cat([x.detach() for x,y in datasets]);y=torch.cat([y.detach() for x,y in datasets])
        datasets.clear();total=0.;self.critic.requires_grad_(True)
        for _ in range(C.critic_epochs):
            perm=torch.randperm(len(x),device=self.device)
            for ids in perm.tensor_split(C.critic_minibatches):
                with self.amp():loss=(self.critic(x[ids])-y[ids]).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('Critic loss nonfinite')
                self.co.zero_grad(set_to_none=True);loss.backward();self.step_optimizer(self.co,self.critic.parameters())
                total+=float(loss.detach())/(C.critic_epochs*C.critic_minibatches);self.counts['critic_updates']+=1
        return total
    def wm_update(self):
        if not self.world_graph_enabled:return super().wm_update()
        if getattr(self.args,'trim_native_graph_cache',False):
            from cuda_graph_memory import trim
            begin=time.perf_counter();trim()
            self.timing['native_graph_cache_trim']=self.timing.get('native_graph_cache_trim',0.)+time.perf_counter()-begin
        from graphed_world import WorldGraph,WorldLoss
        self._frozen_object_codes=None;self.world.requires_grad_(True);self.packed._object_codes=None
        begin=time.perf_counter();total=0.
        for _ in range(self.wm_batches):
            b=self.mixed_sample(self.wm_batch,8);p=self.bind_packed(b['contexts'],b['clock'][:,0])
            self.wo.zero_grad(set_to_none=True)
            if p.route.max_worlds>self.world_graph_padding:
                self.world_graph_stats['eager_route_overflow']+=1;loss=WorldLoss(self)(b['state'][:,0],b['target'],b['next_state']);loss.backward()
            else:
                if self._world_graph is None:
                    setup=time.perf_counter();self._world_graph=WorldGraph(self,b,padding=self.world_graph_padding)
                    self.world_graph_stats['builds']+=1;self.world_graph_stats['capture_seconds']+=time.perf_counter()-setup
                loss,_=self._world_graph.replay(b);self._world_graph.copy_gradients();self.world_graph_stats['replays']+=1
            if not torch.isfinite(loss):raise FloatingPointError('World graph loss nonfinite')
            self.step_optimizer(self.wo,self.world.parameters());total+=float(loss.detach())/self.wm_batches;self.counts['wm_updates']+=1
        self.packed._object_codes=None;torch.cuda.synchronize();self.timing['world_optimization']+=time.perf_counter()-begin
        return total
    def actor_micro(self,b,lo,hi):
        p=self.bind_packed(b['contexts'][lo:hi],b['clock'][lo:hi,0])
        if p.route.max_worlds>self.graph_padding or hi-lo!=self.microbatch:
            self.graph_stats['eager_route_overflow']+=1;return super().actor_micro(b,lo,hi)
        if self._actor_graph is None:
            # Capture/warm-up are setup. Preserve the training noise stream.
            rng=torch.cuda.get_rng_state();begin=time.perf_counter()
            accumulated=[x.grad.clone() if x.grad is not None else None for x in self.actor.parameters()]
            self._actor_graph=ActorGraph(self,b,lo,hi,padding=self.graph_padding)
            for x,g in zip(self.actor.parameters(),accumulated):x.grad=g
            torch.cuda.set_rng_state(rng);self.graph_stats['capture_seconds']+=time.perf_counter()-begin;self.graph_stats['builds']+=1
        outputs=self._actor_graph.replay(b,lo,hi);loss,states,clocks,rewards,dones,last=outputs
        # Captured autograd.grad writes isolated static buffers. Accumulate
        # into the optimizer's ORIGINAL Actor parameters exactly once/micro.
        for original,gradient in zip(self._actor_graph.parameters,self._actor_graph.gradients):
            if original.grad is None:original.grad=gradient.clone()
            else:original.grad.add_(gradient)
        if not torch.isfinite(loss):raise FloatingPointError('Graph Actor loss nonfinite')
        data=historical_targets(self,list(states.unbind()),list(clocks.unbind()),b['contexts'][lo:hi],list(rewards.unbind()),list(dones.unbind()),last)
        self.graph_stats['replays']+=1
        return float(loss.detach())*(hi-lo)/self.actor_starts,data

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'data_aligned');p.add_argument('--name',required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--microbatch',type=int,default=256);p.add_argument('--graph-padding',type=int,default=32)
    p.add_argument('--optimization',choices=list(PROFILES),default='paper_equations');p.add_argument('--paper-preflight',action='store_true')
    p.add_argument('--world-graph',action='store_true',help='Opt-in H8 CUDA graph; paired gradients and full2048x16 short benchmark verified')
    p.add_argument('--world-graph-padding',type=int,default=128)
    p.add_argument('--native-streams',type=int,default=0)
    p.add_argument('--vectorized-support',action='store_true');p.add_argument('--trim-native-graph-cache',action='store_true')
    p.add_argument('--shared-neural-pool',action='store_true');p.add_argument('--historical-chunk-steps',type=int,default=24)
    p.add_argument('--release-critic-sources',action='store_true');p.add_argument('--alias-reference-buffers',action='store_true')
    a=p.parse_args();a.resume=None;a.compile_fk=False;a.no_checkpoint=True;a.smoke=False;t=None
    try:
        t=GraphExecutionTrainer(a)
        if a.paper_preflight:t.paper_preflight()
        else:t.run()
    except BaseException:
        out=ROOT/'runs'/a.name;out.mkdir(parents=True,exist_ok=True);(out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc(),'counts':t.counts if t else None},indent=2));raise
if __name__=='__main__':main()
