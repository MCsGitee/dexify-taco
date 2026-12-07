"""Same paper budgets, staged and parity-tested computation optimizations."""
from pathlib import Path
import sys,argparse,json,traceback,time,copy,shutil
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import torch
from torch.profiler import record_function as span
from train_b2_fast import FastTrainer
from optimization_profile import PROFILES
from execution_actor import actor_micro
from packed_transfer import append_vector
from packed_reward import reward,termination
from online_normalization import update_input_statistics

class ExecutionTrainer(FastTrainer):
    def __init__(self,args):
        self._frozen_object_codes=None
        super().__init__(args)
        self._history_noise_widths=self.packed.lower.new_zeros(97)
        self._history_noise_widths[:22]=.01;self._history_noise_widths[22:44]=.5
        self._history_noise_widths[88:91]=.05;self._history_noise_widths[94:97]=.2
        c=json.loads((self.out/'contract.json').read_text())
        c['execution_revision']='20261207: detached time-batched Critic, frozen-Actor-stage code cache, FP32 packed pinned replay'
        c['execution_only']['native_physics']='unchanged per-object synchronous native stepping'
        c['execution_only']['neural_graph_capture']=False
        (self.out/'contract.json').write_text(json.dumps(c,indent=2))
        shutil.copyfile(__file__,self.out/'source/train_execution.py')
    @torch.no_grad()
    def collect(self,steps):
        begin=time.perf_counter();p=self.packed;local_times={k:0. for k in ['gather','route','actor','physics_host','physics_sync','next_geometry','reward','wm_features','history','replay_copy','replay_commit','reset_sampling','reset_fk','total']}
        for step in range(steps):
            mark=time.perf_counter();states=torch.cat([g.env.state() for g in self.groups]);localclock=torch.cat([g.env.clock for g in self.groups]);local_times['gather']+=time.perf_counter()-mark
            mark=time.perf_counter();clock=localclock+p.context_offsets[torch.tensor(self.physical_context,device=self.device)];self.bind_packed(self.physical_context,clock);local_times['route']+=time.perf_counter()-mark
            memory={k:torch.cat([g.env.memory[k] for g in self.groups]) for k in self.groups[0].env.memory}
            history=torch.cat([g.history for g in self.groups]);mark=time.perf_counter();kin=p.kinematics(states);geometry=p.geometry(states,kin,True);local_times['gather']+=time.perf_counter()-mark
            mark=time.perf_counter()
            with self.amp():raw=self.actor(p.actor_observation(states,clock,history,kin,geometry))
            local_times['actor']+=time.perf_counter()-mark
            results=[];offset=0
            mark=time.perf_counter()
            if getattr(self,'shared_native_stream',False):
                from shared_stream_physics import step_groups
                results=step_groups(self.groups,raw,True,streams=getattr(self,'native_streams',None))
            else:
                for g in self.groups:
                    g.p.set_context(g.env.clip_ids);results.append(g.env.step(raw[offset:offset+g.n],True));offset+=g.n
            local_times['physics_host']+=time.perf_counter()-mark
            ns=torch.cat([x[0] for x in results]);action=torch.cat([x[1] for x in results]);target=torch.cat([x[2] for x in results])
            newmemory={k:torch.cat([g.env.memory[k] for g in self.groups]) for k in memory}
            mark=time.perf_counter();nextkin=p.kinematics(ns);nextgeometry=p.geometry(ns,nextkin);local_times['next_geometry']+=time.perf_counter()-mark
            mark=time.perf_counter();rewards=reward(p,ns,clock,memory,newmemory,nextkin,nextgeometry);done=termination(p,ns,clock,nextkin,False);local_times['reward']+=time.perf_counter()-mark
            mark=time.perf_counter()
            with self.amp():p.bind_codes(self.world.object_code);features=p.world_features(states,target,self.world.object_code,kin,geometry)
            update_input_statistics(self.world,features);local_times['wm_features']+=time.perf_counter()-mark
            mark=time.perf_counter();frame=p.noisy_hand_frame(ns,newmemory['action1'],kin=nextkin)
            next_history=torch.cat((history[:,:,1:],frame[:,:,None]),2);self.bank.begin();offset=0
            local_times['history']+=time.perf_counter()-mark
            values={'state':states,'next_state':ns,'raw':action,'target':target,'reward':rewards,'clock':localclock,'done':done,'sigma':torch.cat([g.env.sigma for g in self.groups])}
            values.update({'memory/'+k:v for k,v in memory.items()})
            mark=time.perf_counter()
            with span('exec/replay_copy'):
                cpu_done=append_vector(self.bank,self.groups,values)
            local_times['replay_copy']+=time.perf_counter()-mark
            pending_reset_history=[]
            for g,result in zip(self.groups,results):
                sl=slice(offset,offset+g.n);end=localclock[sl]>=g.p.cap(localclock[sl]);dn=done[sl]
                prob=g.sampler.record(localclock[sl],rewards[sl],dn&~end,end,torch.zeros_like(dn))
                if prob is not None:g.probability=prob
                self.object_coverage.add(g.index)
                for clip in g.env.clip_ids.unique().tolist():self.clip_coverage.add((g.index,int(clip)))
                g.history=next_history[sl].clone()
                if bool(cpu_done[sl].any()):
                    mark=time.perf_counter()
                    ids=dn.nonzero().flatten();frames=g.p.bins.sample(len(ids));focus=torch.rand(len(ids),device=self.device)>=.5
                    if focus.any():frames[focus]=g.p.bins.sample(int(focus.sum()),g.probability)
                    g.env.assign_random_clips(ids,frames)
                    local_times['reset_sampling']+=time.perf_counter()-mark
                    mark=time.perf_counter()
                    reset_state=g.env.state()[ids];reset_action=g.env.memory['action1'][ids]
                    # Draw at the original point in the per-group RNG order;
                    # defer only deterministic FK, never reset/noise sampling.
                    noise=(2*torch.rand(len(ids),2,97,device=self.device)-1)*self._history_noise_widths
                    pending_reset_history.append((g,ids,reset_state,reset_action,noise))
                    local_times['reset_fk']+=time.perf_counter()-mark
                offset+=g.n
            if pending_reset_history:
                reset_state=torch.cat([x[2] for x in pending_reset_history]);reset_action=torch.cat([x[3] for x in pending_reset_history])
                reset_frame=p.hand_frame(reset_state,reset_action)+torch.cat([x[4] for x in pending_reset_history])
                offset=0
                for g,ids,_,_,_ in pending_reset_history:
                    g.history[ids]=reset_frame[offset:offset+len(ids),:,None].expand(-1,-1,10,-1);offset+=len(ids)
            mark=time.perf_counter();self.bank.finish();self.counts['real_transitions']+=self.total_envs;local_times['replay_commit']+=time.perf_counter()-mark
            if steps>=32 and (step+1)%8==0:self.emit('initial_collection_vector_steps',completed_steps=step+1,total_steps=steps)
        torch.cuda.synchronize();local_times['total']=time.perf_counter()-begin;self.timing['real_collection']+=local_times['total']
        for k,v in local_times.items():self.timing['collect_'+k]=self.timing.get('collect_'+k,0.)+v

    def actor_micro(self,b,lo,hi):return actor_micro(self,b,lo,hi)
    def actor_update(self):
        self.world.requires_grad_(False)
        with torch.no_grad(),span('exec/object_codes_frozen_actor'):
            self.packed.bind_codes(self.world.object_code);self._frozen_object_codes=self.packed._object_codes.detach()
        try:
            with span('exec/actor_and_critic_update'):return super().actor_update()
        finally:
            self._frozen_object_codes=None;self.packed._object_codes=None
    def wm_update(self):
        # Trainable encoder: refresh graph on EVERY WM optimizer batch.
        self._frozen_object_codes=None;self.packed._object_codes=None
        with span('exec/wm'):return super().wm_update()

    def world_forward(self,*args,**kwargs):
        # Kept as a public, separately compilable H8 kernel boundary. The
        # compiler experiment must prove full H8 loss/gradient parity first.
        from packed_protocol import world_forward
        return world_forward(*args,**kwargs)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'data_aligned');p.add_argument('--name',required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--microbatch',type=int,default=512)
    p.add_argument('--optimization',choices=list(PROFILES),default='paper_equations');p.add_argument('--paper-preflight',action='store_true')
    a=p.parse_args();a.resume=None;a.compile_fk=False;a.no_checkpoint=True;a.smoke=False;t=None
    try:
        t=ExecutionTrainer(a)
        if a.paper_preflight:t.paper_preflight()
        else:t.run()
    except BaseException:
        out=ROOT/'runs'/a.name;out.mkdir(parents=True,exist_ok=True)
        (out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc(),'counts':t.counts if t else None},indent=2));raise
if __name__=='__main__':main()
