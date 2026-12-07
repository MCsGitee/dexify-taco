"""TACO B2 reference semantics with mixed-object GPU neural batches.

One shared WM/Actor/Critic; original H8/H24 and optimizer update budgets.
Only immutable physical assets still execute in groups; the neural computation
and differentiable geometry execute mixed batches across those same objects.
"""
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import sys,argparse,json,time,math,gc,copy,traceback,shutil
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import numpy as np,torch
from train_full_taco import FullTrainer
from train_aligned import AlignedTrainer
from multiclip import MultiClipWorlds
from context_replay import ContextReplay,ReplayView
from clip_sampling import make_return_sampler
from packed_protocol import PackedProtocol,world_forward
from packed_reward import reward,termination
from online_normalization import update_input_statistics
from optimization_profile import PROFILES,description,wm_loss
from networks import ema_update
from paper_config import PAPER as C,config_dict
from returns import gae

class FastTrainer(AlignedTrainer):
    def __init__(self,args):
        self.asset_cache={};self.bank=None;self.packed=None;self.optimization=PROFILES[args.optimization]
        self.microbatch=args.microbatch;self.last_optimizer_stats={};self.optim_steps=defaultdict(int)
        FullTrainer.__init__(self,args)
        self.packed=PackedProtocol([self.protocol(i) for i in range(len(self.rows))],self.device)
        self.world.protocol=self.packed;self.actor.protocol=self.packed;self.ema.protocol=self.packed
        self.panel=self.make_panel(863);(self.out/'evaluation_panel.json').write_text(json.dumps(self.panel,indent=2))
        # Adam remains Adam; fused kernel avoids Python dispatch per parameter.
        self.wo=torch.optim.Adam(self.world.parameters(),lr=C.lr,fused=True)
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=C.lr,betas=C.actor_betas,fused=True)
        self.co=torch.optim.Adam(self.critic.parameters(),lr=C.lr,fused=True)
        contract=json.loads((self.out/'contract.json').read_text())
        contract.update(method='Dexify TACO B2 and source-isolated split; packed mixed-object observation/geometry/learning',
             scope='TACO train partition after whole-source sibling exclusion',
             native_physics_grouping='all eligible meshes with nonzero multinomial allocation; total4096; sqrt(frame count) allocation',
             batching='mixed-object WM16x2048/H8; Actor4096/H24 with microbatch accumulation and one optimizer step; combined Critic5x4',
             replay_on_redraw='global replay retained; explicit context and episode boundaries prevent cross-scene windows',
             critic_steps_per_joint_iteration=20,
             optimization_profile=description(self.optimization),effective_actor_starts=self.actor_starts,actor_microbatch=self.microbatch,
             compiled_floating_arithmetic=False,fused_Adam=True,TACO_activity='both original hands, one object, no parking',
             TACO_allocation='all bimanual; never manufacture single-hand samples to force full-source50/50',
             split=self.manifest['partition'],heldout_test=True,all_accepted_used_as_training=False,
             physical_profile=json.loads((ROOT/'physics_profile.json').read_text()),
             replay='global1000x4096 with exact context/clip boundaries, retained on redraw',
             source_scope='TACO-only, full seven-source+EgoHOR not locally available',
             normalization='cumulative measured input moments; state loss dimensions/time explicitly controlled by optimization profile',
             execution_only={'mixed_object_SDF_atlas':True,'one_neural_batch_per_control_step':True,'actor_gradient_accumulation':True,'native_physics':'original per-object step and synchronization; single-barrier experiment rejected by parity test','neural_graph_capture':False})
        (self.out/'contract.json').write_text(json.dumps(contract,indent=2))
        self.emit('packed_protocol_initialized',assets=len(self.packed.asset_points),reference_frames=self.packed.frames,
                  actor_microbatch=self.microbatch,optimization_profile=description(self.optimization))

    def redraw(self,allocation=None):
        begin=time.perf_counter()
        if self.bank is None:self.bank=ContextReplay(self.replay_capacity,self.total_envs)
        else:self.bank.context_boundary();self.groups=[];gc.collect();torch.cuda.empty_cache()
        weights=np.array([r['weight'] for r in self.rows]);weights/=weights.sum()
        counts=np.random.multinomial(self.total_envs,weights);self.groups=[];offset=0
        sigmas=torch.tensor(C.noise_levels,device=self.device)[torch.randperm(self.total_envs,device=self.device)%4]
        for i in np.flatnonzero(counts):
            p=self.protocol(int(i));n=int(counts[i]);env=MultiClipWorlds(p,n);env.sigma=sigmas[offset:offset+n].clone()
            env.failure_directory=self.out/'physics_failures'/str(i);env.failure_context={'object_index':int(i),'object_id':self.rows[i]['object_id'],'reference_directory':self.rows[i]['directory']}
            history=p.noisy_hand_frame(env.state(),env.memory['action1'])[:,:,None].repeat(1,1,10,1)
            sampler=make_return_sampler(p,n)
            g=SimpleNamespace(index=int(i),p=p,n=n,env=env,columns=torch.arange(offset,offset+n),history=history,replay=ReplayView(self.bank,int(i)),sampler=sampler,probability=sampler._distribution())
            self.groups.append(g);offset+=n
            if len(self.groups)%25==0:self.emit('building_physical_contexts',groups_built=len(self.groups),worlds_built=offset)
        self.physical_context=np.concatenate([np.full(g.n,g.index,dtype=np.int64) for g in self.groups]);self.probabilities=np.array([g.n for g in self.groups])/self.total_envs
        self.timing['object_scene_redraw']+=time.perf_counter()-begin
        self.emit('objects_redrawn',physical_environment_total=offset,bimanual_environments=offset,single_hand_environments=0,
                  physical_object_groups=len(self.groups),replay_retained=min(self.bank.written,self.bank.steps)*self.total_envs)

    def bind_packed(self,contexts,clock):
        p=self.packed;p.use_route(p.make_route(contexts,clock));self.world.protocol=p;self.actor.protocol=p;self.ema.protocol=p;return p

    @torch.no_grad()
    def collect(self,steps):
        begin=time.perf_counter();p=self.packed
        for step in range(steps):
            states=torch.cat([g.env.state() for g in self.groups]);localclock=torch.cat([g.env.clock for g in self.groups])
            clock=localclock+p.context_offsets[torch.tensor(self.physical_context,device=self.device)]
            self.bind_packed(self.physical_context,clock)
            memory={k:torch.cat([g.env.memory[k] for g in self.groups]) for k in self.groups[0].env.memory}
            history=torch.cat([g.history for g in self.groups]);kin=p.kinematics(states);geometry=p.geometry(states,kin,True)
            with self.amp():raw=self.actor(p.actor_observation(states,clock,history,kin,geometry))
            results=[];offset=0
            for g in self.groups:
                g.p.set_context(g.env.clip_ids);results.append(g.env.step(raw[offset:offset+g.n],True));offset+=g.n
            ns=torch.cat([x[0] for x in results]);action=torch.cat([x[1] for x in results]);target=torch.cat([x[2] for x in results])
            newmemory={k:torch.cat([g.env.memory[k] for g in self.groups]) for k in memory}
            nextkin=p.kinematics(ns);nextgeometry=p.geometry(ns,nextkin)
            rewards=reward(p,ns,clock,memory,newmemory,nextkin,nextgeometry);done=termination(p,ns,clock,nextkin,False)
            with self.amp():p.bind_codes(self.world.object_code);features=p.world_features(states,target,self.world.object_code,kin,geometry)
            update_input_statistics(self.world,features)
            frame=p.noisy_hand_frame(ns,newmemory['action1'],kin=nextkin)
            next_history=torch.cat((history[:,:,1:],frame[:,:,None]),2);self.bank.begin();offset=0
            for g,result in zip(self.groups,results):
                sl=slice(offset,offset+g.n);end=localclock[sl]>=g.p.cap(localclock[sl]);dn=done[sl]
                prob=g.sampler.record(localclock[sl],rewards[sl],dn&~end,end,torch.zeros_like(dn))
                if prob is not None:g.probability=prob
                self.bank.append_group(g.index,g.columns,states[sl],ns[sl],action[sl],target[sl],{k:v[sl] for k,v in memory.items()},rewards[sl],localclock[sl],dn,g.env.sigma)
                self.object_coverage.add(g.index)
                for clip in g.env.clip_ids.unique().tolist():self.clip_coverage.add((g.index,int(clip)))
                g.history=next_history[sl].clone()
                if dn.any():
                    ids=dn.nonzero().flatten();frames=g.p.bins.sample(len(ids));focus=torch.rand(len(ids),device=self.device)>=.5
                    if focus.any():frames[focus]=g.p.bins.sample(int(focus.sum()),g.probability)
                    g.env.assign_random_clips(ids,frames)
                    g.history[ids]=g.p.noisy_hand_frame(g.env.state()[ids],g.env.memory['action1'][ids])[:,:,None].repeat(1,1,10,1)
                offset+=g.n
            self.bank.finish();self.counts['real_transitions']+=self.total_envs
            if steps>=32 and (step+1)%8==0:self.emit('initial_collection_vector_steps',completed_steps=step+1,total_steps=steps)
        torch.cuda.synchronize();self.timing['real_collection']+=time.perf_counter()-begin

    def mixed_sample(self,batch,H=1,past=0,real=False):
        groups,weights=self.pool(H,past,real);counts=self.allocate(batch,weights);parts=[];contexts=[]
        for g,n in zip(groups,counts):
            if n:
                parts.append(g.replay.sample(int(n),H,past=past,recent=200 if real else None,max_sigma=.2 if real else None,device=self.device));contexts.extend([g.index]*int(n))
        result={k:torch.cat([x[k] for x in parts]) for k in parts[0] if k!='memory'}
        result['memory']={k:torch.cat([x['memory'][k] for x in parts]) for k in parts[0]['memory']}
        result['contexts']=np.array(contexts,dtype=np.int64)
        offsets=self.packed.context_offsets[torch.tensor(contexts,device=self.device)]
        result['clock']=result['clock']+offsets[:,None]
        permutation=torch.randperm(batch,device=self.device);cpu_permutation=permutation.cpu().numpy()
        for key,value in list(result.items()):
            if isinstance(value,torch.Tensor):result[key]=value[permutation]
        result['memory']={k:v[permutation] for k,v in result['memory'].items()}
        result['contexts']=result['contexts'][cpu_permutation]
        return result

    def step_optimizer(self,opt,parameters):
        params=[p for p in parameters if p.grad is not None]
        if self.optimization.gradient_clip_norm is not None:
            norm=torch.nn.utils.clip_grad_norm_(params,self.optimization.gradient_clip_norm,error_if_nonfinite=True)
        else:
            norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in params]))
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradient; stop, never clip to hide it')
        opt.step();key='world' if opt is self.wo else 'actor' if opt is self.ao else 'critic'
        self.optim_steps[key]+=1;self.last_optimizer_stats[key]={'preclip_norm':float(norm),'clip_enabled':self.optimization.gradient_clip_norm is not None,
              'clip_triggered':bool(norm>self.optimization.gradient_clip_norm) if self.optimization.gradient_clip_norm is not None else False}
        return float(norm)

    def wm_update(self):
        begin=time.perf_counter();self.world.requires_grad_(True);total=0.;p=self.packed
        for _ in range(self.wm_batches):
            b=self.mixed_sample(self.wm_batch,8);self.bind_packed(b['contexts'],b['clock'][:,0]);p.bind_codes(self.world.object_code)
            pred=b['state'][:,0];loss=0.
            for t in range(8):
                kin=p.kinematics(pred);geometry=p.geometry(pred,kin)
                with self.amp():pred=world_forward(self.world,p,pred,b['target'][:,t],kin,geometry)
                loss+=wm_loss(p,pred,b['next_state'][:,t],self.optimization)/(8 if self.optimization.time_reduction=='mean' else 1)
            if not torch.isfinite(loss):raise FloatingPointError('WM loss nonfinite')
            self.wo.zero_grad(set_to_none=True);loss.backward();self.step_optimizer(self.wo,self.world.parameters());total+=float(loss.detach())/self.wm_batches
            self.counts['wm_updates']+=1
        torch.cuda.synchronize();self.timing['world_optimization']+=time.perf_counter()-begin;return total

    def limit_value(self,value):
        return value.clamp(max=(8.2/C.control_hz)/(1-C.gamma)) if self.optimization.value_upper_bound else value

    def actor_micro(self,b,lo,hi):
        p=self.bind_packed(b['contexts'][lo:hi],b['clock'][lo:hi,0]);p.bind_codes(self.world.object_code)
        state=b['state'][lo:hi,0].detach();clock=b['clock'][lo:hi,0];memory={k:v[lo:hi].clone() for k,v in b['memory'].items()}
        histstate=b['history_state'][lo:hi];hista=b['history_action'][lo:hi];B,T=histstate.shape[:2]
        history=p.noisy_hand_frame(histstate.reshape(-1,125),hista.reshape(-1,2,28)).reshape(B,T,2,97).transpose(1,2).detach()
        kin=p.kinematics(state);geometry=p.geometry(state,kin,True);ret=0.;alive=state.new_ones(B);observations=[];rewards=[];dones=[]
        for t in range(self.H):
            with self.amp():raw=self.actor(p.actor_observation(state,clock,history,kin,geometry))
            target,new=p.controller.step(p.ref_qpos[clock].reshape(-1,2,28),raw,memory)
            with self.amp():nxt=world_forward(self.world,p,state,target,kin,geometry)
            nextkin=p.kinematics(nxt);nextgeometry=p.geometry(nxt,nextkin,True)
            r=reward(p,nxt,clock,memory,new,nextkin,nextgeometry);d=termination(p,nxt,clock,nextkin)
            with torch.no_grad():observations.append(p.critic_observation(state,clock,kin,geometry))
            rewards.append(r.detach());dones.append(d.detach());ret=ret+C.gamma**t*alive*r;alive=alive*(1-d)
            state=nxt;kin=nextkin;geometry=nextgeometry;memory=new;clock=p.advance(clock)
            history=torch.cat((history[:,:,1:],p.noisy_hand_frame(state,memory['action1'],kin=kin)[:,:,None]),2)
        end=p.critic_observation(state,clock,kin,geometry)
        with self.amp():value=self.limit_value(self.critic(end))
        loss=-(ret+C.gamma**self.H*alive*value).mean()
        if not torch.isfinite(loss):raise FloatingPointError('Actor loss nonfinite')
        (loss*B/self.actor_starts).backward()
        with torch.no_grad(),self.amp():
            values=torch.stack([self.critic(o) for o in observations]);last=self.critic(end.detach())
            returns=self.limit_value(gae(values,last,torch.stack(rewards),torch.stack(dones)))
        return float(loss.detach())*B/self.actor_starts,(torch.cat(observations),returns.flatten())

    def actor_update(self):
        begin=time.perf_counter();self.world.requires_grad_(False);self.critic.requires_grad_(False);self.ao.zero_grad(set_to_none=True)
        b=self.mixed_sample(self.actor_starts,1,past=9);total=0.;imagined=[]
        for lo in range(0,self.actor_starts,self.microbatch):
            loss,data=self.actor_micro(b,lo,min(lo+self.microbatch,self.actor_starts));total+=loss;imagined.append(data)
        norm=self.step_optimizer(self.ao,self.actor.parameters());ema_update(self.ema,self.actor);self.counts['actor_updates']+=1
        torch.cuda.synchronize();self.timing['actor_bptt']+=time.perf_counter()-begin
        begin=time.perf_counter();p=self.packed;b=self.mixed_sample(self.real_batch,16,real=True);B,H=b['state'].shape[:2]
        with torch.no_grad():
            routeids=np.repeat(b['contexts'],H);self.bind_packed(routeids,b['clock'].flatten())
            ro=p.critic_observation(b['state'].reshape(-1,125),b['clock'].flatten()).reshape(B,H,-1)
            self.bind_packed(b['contexts'],b['clock'][:,-1]);end=p.critic_observation(b['next_state'][:,-1],p.advance(b['clock'][:,-1]))
            with self.amp():values=self.critic(ro).T;last=self.critic(end)
            targets=self.limit_value(gae(values,last,b['reward'].T,b['done'].float().T))
        imagined.append((ro.reshape(-1,p.critic_dim),targets.T.flatten()));self.last_critic_combined_loss=self.fit_combined(imagined)
        torch.cuda.synchronize();self.timing['critic_optimization']+=time.perf_counter()-begin
        return total,norm,self.last_critic_combined_loss,self.last_critic_combined_loss

    def fit_combined(self,datasets):
        x=torch.cat([x.detach() for x,y in datasets]);y=torch.cat([y.detach() for x,y in datasets]);total=0.;self.critic.requires_grad_(True)
        for _ in range(C.critic_epochs):
            perm=torch.randperm(len(x),device=self.device)
            for ids in perm.tensor_split(C.critic_minibatches):
                with self.amp():loss=(self.critic(x[ids])-y[ids]).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('Critic loss nonfinite')
                self.co.zero_grad(set_to_none=True);loss.backward();self.step_optimizer(self.co,self.critic.parameters())
                total+=float(loss.detach())/(C.critic_epochs*C.critic_minibatches);self.counts['critic_updates']+=1
        return total

    def emit(self,kind,**fields):
        if self.last_optimizer_stats:fields['optimization_monitor']=copy.deepcopy(self.last_optimizer_stats)
        return super().emit(kind,**fields)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=ROOT/'data_aligned');parser.add_argument('--name',required=True)
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--paper-preflight',action='store_true');parser.add_argument('--microbatch',type=int,default=256)
    parser.add_argument('--optimization',choices=list(PROFILES),default='paper_equations');args=parser.parse_args()
    args.resume=None;args.compile_fk=False;args.no_checkpoint=True;args.smoke=False;trainer=None
    try:
        trainer=FastTrainer(args)
        if args.paper_preflight:trainer.paper_preflight()
        else:trainer.run()
    except BaseException:
        out=ROOT/'runs'/args.name;out.mkdir(parents=True,exist_ok=True)
        (out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc(),'counts':trainer.counts if trainer else None},indent=2));raise
if __name__=='__main__':main()
