"""Dexify reported settings, corrected observation/data/context semantics.

The table8/9 recipe is immutable. Numerical choices absent from the paper are
declared in the contract; no old model/optimizer state is loaded.
"""
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
import argparse,sys,json,time,math,gc,traceback,hashlib,copy
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import torch,numpy as np
from train_full_taco import FullTrainer
from returns import gae
from networks import ema_update
from multiclip import MultiClipProtocol,MultiClipWorlds
from context_replay import ContextReplay,ReplayView
from clip_sampling import make_return_sampler
from online_normalization import update_input_statistics
from rewards import reward,termination
from paper_config import PAPER as C,config_dict

class AlignedTrainer(FullTrainer):
    def __init__(self,args):
        if getattr(args,'resume',None):raise ValueError('Aligned architecture/data starts fresh; no old checkpoint allowed')
        self.asset_cache={};self.bank=None;self.prior_actor_models={}
        super().__init__(args)
        self.learning_rows={}
        manifest=json.loads((args.data/'packed_manifest.json').read_text())
        for cls in ['single_hand','bimanual']:
            if not any(r['activity_class']==cls for r in self.rows):raise ValueError('Missing real reference stratum '+cls)
        contract=json.loads((self.out/'contract.json').read_text())
        contract.update(method='Dexify published settings with object-conditioned activity, complete other-hand observation, joint TD objectives',
                        replication_scope='Sharpa1x localTACO; seven-source/EgoHOR data absent, never fabricated',
                        native_physics_grouping='multinomial object allocation, no fixed16-object cap; identical-mesh worlds grouped only for execution',
                        batching='WM16 optimizer batches; Actor one global4096-start/H24 update; combined real+imagined Critic5epochs/4minibatches',
                        replay_on_redraw='one global1000x4096 buffer retained with immutable object/activity context and reset boundaries',
                        hand_allocation='exact2048 single-hand +2048 bimanual environments; per-stratum object probabilities proportional sqrt(frames)',
                        old_weights_loaded=False,all_accepted_used_as_training=False,heldout_test=True,
                        partition=manifest['partition'],normalization='cumulative empirical input stats updated from fresh real transitions; raw Eq2 state L2; no fixed initial-axis scaling',
                        execution_only={'eager_fp32_geometry':True,'activation_checkpoint':False,'fk_shared':True,'future_frames_vectorized':True,'compiler_enabled':False},
                        critic_steps_per_joint_iteration=20,
                        author_unreported_details=config_dict()['implementation_choices'])
        (self.out/'contract.json').write_text(json.dumps(contract,indent=2))
        (self.out/'source/train_aligned.py').write_bytes(Path(__file__).read_bytes())
        self.panel=self.make_panel(863)
        (self.out/'evaluation_panel.json').write_text(json.dumps(self.panel,indent=2))

    def emit(self,kind,**fields):
        if hasattr(self,'rows'):
            fields.setdefault('objects_exposed',len({self.rows[i]['object_id'] for i in self.object_coverage}))
            fields.setdefault('object_activity_groups_exposed',len(self.object_coverage))
        return super().emit(kind,**fields)

    def protocol(self,index):
        if index in self.cache:return self.cache[index]
        p=MultiClipProtocol(self.rows[index]['directory'],self.device)
        key=(self.rows[index]['object_id'],self.rows[index]['scale'])
        if key in self.asset_cache:
            asset=self.asset_cache[key];p.sdf=asset['sdf'];p._buffers['object_points']=asset['points']
        else:self.asset_cache[key]={'sdf':p.sdf,'points':p.object_points}
        self.cache[index]=p;return p

    def bind(self,g,clock=None):
        p=g.p
        if clock is not None:p.set_context(p.frame_clip[clock.long()])
        elif getattr(g,'env',None) is not None:p.set_context(g.env.clip_ids)
        self.p=p;self.world.protocol=p;self.actor.protocol=p;self.ema.protocol=p
        return p

    def redraw(self,allocation=None):
        begin=time.perf_counter()
        if allocation is not None:raise ValueError('Fresh aligned run cannot import old allocation')
        if self.bank is None:self.bank=ContextReplay(self.replay_capacity,self.total_envs)
        else:
            self.bank.context_boundary();self.groups=[];gc.collect();torch.cuda.empty_cache()
        counts=np.zeros(len(self.rows),dtype=int)
        for cls in ['single_hand','bimanual']:
            indices=np.array([i for i,r in enumerate(self.rows) if r['activity_class']==cls])
            # Paper C4 weights OBJECTS by sqrt(total frames), not each
            # left/right activity variant separately. Split an object's
            # allocation among its variants by their measured frame counts.
            object_frames={}
            for i in indices:
                oid=self.rows[i]['object_id'];object_frames[oid]=object_frames.get(oid,0)+self.rows[i]['frames']
            weights=np.array([self.rows[i]['frames']/math.sqrt(object_frames[self.rows[i]['object_id']]) for i in indices],dtype=float)
            weights/=weights.sum()
            counts[indices]=np.random.multinomial(self.total_envs//2,weights)
        sigma_order=torch.randperm(self.total_envs,device=self.device)%4
        sigma_values=torch.tensor(C.noise_levels,device=self.device)[sigma_order]
        self.groups=[];offset=0
        for index in np.flatnonzero(counts):
            n=int(counts[index]);p=self.protocol(int(index));env=MultiClipWorlds(p,n)
            env.sigma=sigma_values[offset:offset+n].clone()
            env.failure_directory=self.out/'physics_failures'/str(index)
            env.failure_context={'object_index':int(index),'object_id':self.rows[index]['object_id'],'reference_directory':self.rows[index]['directory']}
            history=p.noisy_hand_frame(env.state(),env.memory['action1'])[:,:,None].repeat(1,1,10,1)
            sampler=make_return_sampler(p,n)
            g=SimpleNamespace(index=int(index),n=n,p=p,env=env,columns=torch.arange(offset,offset+n),history=history,
                              replay=ReplayView(self.bank,int(index)),sampler=sampler,probability=sampler._distribution())
            self.groups.append(g);offset+=n
            if len(self.groups)%20==0:self.emit('building_physical_contexts',completed_groups=len(self.groups),worlds_built=offset,
                                               cuda_allocated_bytes=torch.cuda.memory_allocated())
        self.probabilities=np.array([g.n for g in self.groups],float)/self.total_envs
        self.timing['object_scene_redraw']+=time.perf_counter()-begin
        self.emit('objects_redrawn',physical_environment_total=offset,
                  single_hand_environments=sum(g.n for g in self.groups if self.rows[g.index]['activity_class']=='single_hand'),
                  bimanual_environments=sum(g.n for g in self.groups if self.rows[g.index]['activity_class']=='bimanual'),
                  physical_object_groups=len(self.groups),unique_objects=len(set(self.rows[g.index]['object_id'] for g in self.groups)),
                  replay_retained_transitions=min(self.bank.steps,self.bank.written)*self.total_envs)

    @torch.no_grad()
    def collect(self,steps):
        begin=time.perf_counter()
        for step in range(steps):
            self.bank.begin()
            for g in self.groups:
                p=self.bind(g);s=g.env.state();clock=g.env.clock.clone();memory={k:v.clone() for k,v in g.env.memory.items()}
                kin=p.kinematics(s)
                with self.amp():raw=self.actor(p.actor_observation(s,clock,g.history,kin))
                ns,action,target,clock=g.env.step(raw,True)
                newkin=p.kinematics(ns)
                r,_=reward(p,s,ns,clock,memory,g.env.memory,kin=newkin);done=termination(p,ns,clock,False,kin=newkin)
                end=clock>=p.cap(clock);prob=g.sampler.record(clock,r,done&~end,end,torch.zeros_like(done))
                if prob is not None:g.probability=prob
                self.bank.append_group(g.index,g.columns,s,ns,action,target,memory,r,clock,done,g.env.sigma)
                with self.amp():features=self.world.raw_features(s,target,kin)
                update_input_statistics(self.world,features)
                self.object_coverage.add(g.index)
                for clip in g.env.clip_ids.unique().tolist():self.clip_coverage.add((g.index,int(clip)))
                frame=p.noisy_hand_frame(ns,g.env.memory['action1'],kin=newkin);g.history=torch.cat((g.history[:,:,1:],frame[:,:,None]),2)
                if done.any():
                    ids=done.nonzero().flatten();frames=p.bins.sample(len(ids))
                    focus=torch.rand(len(ids),device=self.device)>=.5
                    if focus.any():frames[focus]=p.bins.sample(int(focus.sum()),g.probability)
                    g.env.assign_random_clips(ids,frames)
                    g.history[ids]=p.noisy_hand_frame(g.env.state()[ids],g.env.memory['action1'][ids])[:,:,None].repeat(1,1,10,1)
                p.set_context(None)
            self.bank.finish();self.counts['real_transitions']+=self.total_envs
            if steps>=32 and (step+1)%8==0:self.emit('initial_collection_vector_steps',completed_steps=step+1,total_steps=steps)
        torch.cuda.synchronize();self.timing['real_collection']+=time.perf_counter()-begin

    @torch.no_grad()
    def normalize(self):
        if self.world.input_count<=0:raise RuntimeError('No measured input statistics')
        self.world.output_scale.fill_(1.)

    def pool(self,H,past=0,real=False):
        rows=[];sizes=[]
        for index in self.bank.weights(recent=200 if real else None):
            t,_=self.bank.legal(index,H,past,200 if real else None,.2 if real else None)
            if len(t):
                p=self.protocol(index);rows.append(SimpleNamespace(index=index,p=p,n=len(t),replay=ReplayView(self.bank,index),env=None));sizes.append(len(t))
        if not rows:raise RuntimeError('No legal measured Replay contexts; do not cross resets')
        return rows,np.asarray(sizes,dtype=float)/sum(sizes)

    def wm_update(self):
        begin=time.perf_counter();self.world.requires_grad_(True);total=0.
        groups,weights=self.pool(8)
        for _ in range(self.wm_batches):
            g=groups[np.random.choice(len(groups),p=weights)];b=self.sample(g,self.wm_batch,8);pred=b['state'][:,0];loss=0.
            for t in range(8):
                with self.amp():pred=self.world(pred,b['target'][:,t])
                loss+=self.world.loss(pred,b['next_state'][:,t])/8
            if not torch.isfinite(loss):raise FloatingPointError('WM loss nonfinite')
            self.wo.zero_grad(set_to_none=True);loss.backward();self.step_optimizer(self.wo,self.world.parameters());total+=float(loss.detach())/self.wm_batches
            self.counts['wm_updates']+=1
        torch.cuda.synchronize();self.timing['world_optimization']+=time.perf_counter()-begin;return total

    def allocate(self,total,weights):
        counts=np.floor(weights*total).astype(int)
        for j in np.argsort(-(weights*total-counts))[:total-counts.sum()]:counts[j]+=1
        return counts

    def actor_update(self):
        begin=time.perf_counter();self.world.requires_grad_(False);self.critic.requires_grad_(False);self.ao.zero_grad(set_to_none=True)
        groups,weights=self.pool(1,past=9);datasets=[];total=0.;starts=0
        for g,n in zip(groups,self.allocate(self.actor_starts,weights)):
            if not n:continue
            b=self.sample(g,int(n),1,past=9);p=g.p;s=b['state'][:,0].detach();clock=b['clock'][:,0];memory=b['memory'];history=self.history(g,b)
            kin=p.kinematics(s);ret=0.;alive=s.new_ones(n);obs=[];rewards=[];dones=[]
            for t in range(self.H):
                with self.amp():raw=self.actor(p.actor_observation(s,clock,history,kin))
                target,nm=p.controller.step(p.ref_qpos[clock].reshape(-1,2,28),raw,memory)
                with self.amp():ns=self.world(s,target,kin)
                newkin=p.kinematics(ns);r,_=reward(p,s,ns,clock,memory,nm,kin=newkin);d=termination(p,ns,clock,True,kin=newkin)
                with torch.no_grad():obs.append(p.critic_observation(s,clock,kin))
                rewards.append(r.detach());dones.append(d.detach());ret=ret+C.gamma**t*alive*r;alive=alive*(1-d)
                s=ns;kin=newkin;memory=nm;clock=p.advance(clock)
                history=torch.cat((history[:,:,1:],p.noisy_hand_frame(s,memory['action1'],kin=kin)[:,:,None]),2)
            endobs=p.critic_observation(s,clock,kin)
            # Original SuperMimic caps only the actor's bootstrap and the TD
            # targets at the theoretical maximum discounted step reward.
            vmax=(8.2/C.control_hz)/(1-C.gamma)
            with self.amp():v=self.critic(endobs).clamp(max=vmax)
            loss=-(ret+C.gamma**self.H*alive*v).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Actor loss nonfinite')
            (loss*n/self.actor_starts).backward();total+=float(loss.detach())*n/self.actor_starts;starts+=int(n)
            with torch.no_grad(),self.amp():
                values=torch.stack([self.critic(o) for o in obs]);last=self.critic(endobs.detach())
                targets=gae(values,last,torch.stack(rewards),torch.stack(dones)).clamp(max=vmax)
            datasets.append((torch.cat(obs).detach(),targets.flatten().detach()))
        if starts!=self.actor_starts:raise RuntimeError('Actor effective batch changed')
        norm=self.step_optimizer(self.ao,self.actor.parameters());ema_update(self.ema,self.actor);self.counts['actor_updates']+=1
        torch.cuda.synchronize();self.timing['actor_bptt']+=time.perf_counter()-begin
        begin=time.perf_counter();imagined_count=len(datasets);groups,weights=self.pool(16,real=True)
        for g,n in zip(groups,self.allocate(self.real_batch,weights)):
            if not n:continue
            b=self.sample(g,int(n),16,real=True);p=g.p;B,H=b['state'].shape[:2]
            with torch.no_grad():
                self.bind(g,b['clock'].flatten());ro=p.critic_observation(b['state'].reshape(-1,125),b['clock'].flatten()).reshape(B,H,-1)
                self.bind(g,b['clock'][:,-1]);end=p.critic_observation(b['next_state'][:,-1],p.advance(b['clock'][:,-1]))
                with self.amp():values=self.critic(ro).T;last=self.critic(end)
                targets=gae(values,last,b['reward'].T,b['done'].float().T).clamp(max=vmax)
            datasets.append((ro.reshape(-1,p.critic_dim),targets.T.flatten()))
        loss=self.critic_fit(datasets)
        self.last_critic_combined_loss=loss
        with torch.no_grad(),self.amp():
            def measured_error(rows):
                count=sum(len(x) for x,y in rows)
                return sum(float((self.critic(x)-y).square().sum()) for x,y in rows)/max(1,count)
            imagined_error=measured_error(datasets[:imagined_count]);real_error=measured_error(datasets[imagined_count:])
        torch.cuda.synchronize();self.timing['critic_optimization']+=time.perf_counter()-begin
        return total,norm,imagined_error,real_error

    def save(self,label,full=False):
        # Real context buffer has one fixed capacity, not one new buffer/group.
        super().save(label,full=False)
        if full:
            begin=time.perf_counter();folder=self.out/'snapshots'/label;folder.mkdir(parents=True,exist_ok=True)
            written=min(self.bank.steps,self.bank.written)
            # Chunk writes prevent a second ~10GB full-buffer staging copy.
            for start in range(0,written,100):
                end=min(start+100,written)
                record={k:getattr(self.bank,k)[start:end] for k in ['state','next_state','raw','target','reward','clock','done','sigma','context']}
                record['memory']={k:v[start:end] for k,v in self.bank.memory.items()};torch.save(record,folder/f'replay_{start}_{end}.pt')
            for g in self.groups:
                torch.save({'qpos':g.env.qpos.cpu(),'qvel':g.env.qvel.cpu(),'clock':g.env.clock.cpu(),'clip_ids':g.env.clip_ids.cpu(),
                            'memory':{k:v.cpu() for k,v in g.env.memory.items()},'noise':g.env.noise.cpu(),'history':g.history.cpu()},folder/f'physical_{g.index}.pt')
            (folder/'metadata.json').write_text(json.dumps({'written':self.bank.written,'capacity_steps':self.bank.steps,'environment_count':self.total_envs,'paper_replay_preserved_across_redraw':True},indent=2))
            self.timing['checkpoint']+=time.perf_counter()-begin

    def make_panel(self,count):
        # Deterministic stratification by object, activity and duration.
        candidates=[]
        for row in self.rows:
            ordered=sorted(row['branches'],key=lambda b:(-b['frames'],b['source']))
            for rank,branch in enumerate(ordered):candidates.append((rank,row['activity_class'],row['object_id'],branch['directory']))
        return [v[3] for v in sorted(candidates)[:count]]

    def evaluate(self,label):
        # A separate host worker evaluates saved checkpoints on an idle GPU;
        # training time never includes sequential863-case inference/rendering.
        checkpoint=self.out/('world_warmup.pt' if label=='before_bptt' else label+'.pt')
        if not checkpoint.exists():raise FileNotFoundError('Evaluation requires saved checkpoint '+str(checkpoint))
        requests=ROOT/'evaluation_queue';requests.mkdir(exist_ok=True)
        request={'run_directory':str(self.out),'checkpoint':str(checkpoint),'panel':str(self.out/'evaluation_panel.json'),
                 'label':label,'repeat':3 if label=='final' else 1,'counts':dict(self.counts),
                 'source_scope':'fixed stratified training-reference panel; explicit TACO-ZS partition evaluated separately',
                 'data':str(self.args.data.resolve())}
        target=requests/(self.out.name+'_'+label+'.json');tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(request,indent=2));tmp.replace(target)
        self.emit('physical_evaluation_queued',label=label,cases=len(self.panel),repeat=request['repeat'])

    def run(self):
        self.collect(64);self.normalize();self.save('initial')
        warmup=2 if self.args.smoke else C.wm_warmup_iterations
        while self.counts['iterations']<warmup:
            i=self.counts['iterations'];self.collect(1 if i%3==2 else 2);wl=self.wm_update();self.counts['iterations']+=1
            self.emit('world_only_warmup',world_loss=wl,online_normalization_samples=int(self.world.input_count))
            if self.counts['iterations']%100==0:self.save('latest');self.curves()
        self.save('world_warmup');self.evaluate('before_bptt')
        end=warmup+1 if self.args.smoke else C.iterations
        while self.counts['iterations']<end:
            i=self.counts['iterations']
            if i and i%1000==0:self.redraw();self.collect(64)
            self.collect(1 if i%3==2 else 2);wl=self.wm_update();al,gn,ci,cr=self.actor_update();self.counts['iterations']+=1
            iteration=self.counts['iterations'];lr=C.lr*(C.lr_final_fraction+(1-C.lr_final_fraction)*.5*(1+math.cos(math.pi*min(iteration/C.lr_decay_iterations,1))))
            for optimizer in [self.wo,self.ao,self.co]:
                for pg in optimizer.param_groups:pg['lr']=lr
            self.emit('joint_update',world_loss=wl,actor_loss=al,actor_grad_norm=gn,critic_combined_loss=self.last_critic_combined_loss,critic_imagined_loss=ci,critic_real_loss=cr,
                      critic_optimizer_steps_this_iteration=20,online_normalization_samples=int(self.world.input_count),lr=lr)
            if iteration%100==0:self.save('latest');self.curves()
            if iteration%1000==0:self.save('iteration_'+str(iteration),full=True);self.evaluate('iteration_'+str(iteration))
        self.save('final',full=True);self.curves();self.emit('complete')

    def paper_preflight(self):
        if self.args.smoke:raise ValueError('Reduced smoke is not paper preflight')
        self.collect(64);self.normalize();wl=self.wm_update();al,grad,ci,cr=self.actor_update();self.counts['iterations']=1
        if self.counts['wm_updates']!=16 or self.counts['actor_updates']!=1 or self.counts['critic_updates']!=20:raise RuntimeError('Effective update budget changed')
        self.emit('aligned_paper_preflight_passed',world_loss=wl,actor_loss=al,actor_grad_norm=grad,critic_combined_loss=ci,
                  physical_environment_total=sum(g.n for g in self.groups),actor_starts=self.actor_starts,actor_horizon=self.H,
                  online_normalization_samples=int(self.world.input_count),cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        self.save('paper_preflight');self.curves()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=ROOT/'data_aligned');parser.add_argument('--name',required=True)
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--smoke',action='store_true');parser.add_argument('--paper-preflight',action='store_true')
    args=parser.parse_args();args.resume=None;args.compile_fk=False;args.no_checkpoint=True;trainer=None
    try:
        trainer=AlignedTrainer(args)
        if args.paper_preflight:trainer.paper_preflight()
        else:trainer.run()
    except BaseException as error:
        folder=ROOT/'runs'/args.name;folder.mkdir(parents=True,exist_ok=True)
        (folder/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc(),'counts':trainer.counts if trainer else None},indent=2))
        raise
if __name__=='__main__':main()
