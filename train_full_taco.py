"""Full accepted TACO corpus, joint learned networks, paper effective budgets.

Native worlds are grouped by immutable collision mesh. Different reference
clips and their support surfaces are assigned per world. Gradients accumulate
across object groups before ONE actor/critic optimizer step; effective batch
sizes/horizons match Tables8/9. An object/clip ID never enters a neural network.
"""
from pathlib import Path
import argparse,sys,json,time,copy,hashlib,random,math,gc,shutil,traceback
from collections import defaultdict,OrderedDict
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'src'))
import numpy as np,torch
from torch.utils.checkpoint import checkpoint
from paper_config import PAPER as C,config_dict
from multiclip import MultiClipProtocol,MultiClipWorlds
from networks import GeometryWorld,SharedHandActor,JointCritic,ema_update
from replay import VectorReplay
from rewards import reward,termination
from physics_capacity import EPA_HORIZON_EDGES
from execution_runtime import compile_fk
from returns import gae
from source_snapshot import snapshot_sources
from dataset_paths import load_manifest
sys.path.insert(0,str(ROOT/'third_party/supermimic'))
from reset_sampling import ReturnSampler,ReturnSamplerCfg

class FullTrainer:
    def __init__(self,args):
        self.args=args;self.start=time.perf_counter();self.timing=defaultdict(float)
        self.out=ROOT/'runs'/args.name;self.out.mkdir(parents=True,exist_ok=False)
        self.manifest=load_manifest(args.data)
        if self.manifest['source_count']!=2060 or self.manifest['accepted_clips']==0:raise ValueError('Full source audit incomplete')
        self.rows=self.manifest['objects'];self.device=torch.device('cuda:0')
        torch.set_num_threads(2);torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32=False
        self.cache=OrderedDict();self.groups=[];self.object_coverage=set();self.clip_coverage=set();self.metrics=[]
        self.counts={'iterations':0,'wm_updates':0,'actor_updates':0,'critic_updates':0,'real_transitions':0,'rejected_physics_transitions':0}
        p=self.protocol(0)
        self.world=GeometryWorld(p).to(self.device);self.actor=SharedHandActor(p).to(self.device);self.critic=JointCritic(p).to(self.device)
        self.ema=copy.deepcopy(self.actor).eval();self.ema.requires_grad_(False)
        self.wo=torch.optim.Adam(self.world.parameters(),lr=C.lr);self.ao=torch.optim.Adam(self.actor.parameters(),lr=C.lr,betas=C.actor_betas);self.co=torch.optim.Adam(self.critic.parameters(),lr=C.lr)
        self.total_envs=32 if args.smoke else 4096
        self.wm_batch=8 if args.smoke else 2048;self.wm_batches=1 if args.smoke else 16
        self.actor_starts=8 if args.smoke else 4096;self.H=4 if args.smoke else 24
        self.real_batch=8 if args.smoke else 2048;self.replay_capacity=128 if args.smoke else 1000
        self.max_groups=2 if args.smoke else 16
        self.manifest_hash=hashlib.sha256((args.data/'packed_manifest.json').read_bytes()).hexdigest()
        resume_path=getattr(args,'resume',None)
        self.resume_state=torch.load(resume_path,map_location='cpu',weights_only=False) if resume_path else None
        if self.resume_state is not None:
            state=self.resume_state
            if state['config']!=config_dict() or state['manifest_sha256']!=self.manifest_hash:
                raise ValueError('Resume changed paper configuration or data manifest')
            counts=state['counts'];i=counts['iterations']
            if counts['wm_updates']!=16*i or counts['actor_updates']!=max(0,i-200) or counts['critic_updates']!=40*max(0,i-200):
                raise ValueError('Resume checkpoint is inside an incomplete outer iteration; refuse partial optimizer state')
        self.panel=[row['branches'][0]['directory'] for row in self.rows[:min(6,len(self.rows))]]
        contract={**config_dict(),'scope':'full_TACO_all_accepted_branches','source_count':self.manifest['source_count'],'accepted_clips':self.manifest['accepted_clips'],
                  'eligible_objects':len(self.rows),'all_accepted_used_as_training':True,'heldout_test':False,'source_manifest_sha256':self.manifest_hash,
                  'environment_count':self.total_envs,'wm_batch':self.wm_batch,'wm_batches_per_iteration':self.wm_batches,'actor_starts':self.actor_starts,'actor_horizon':self.H,
                  'smoke_parameter_overrides':args.smoke,'network_weights_shared_across_all_objects':True,'old_weights_loaded':False,
                  'execution_only':{'future_frames_vectorized':True,'same_state_fk_shared':True,'fk_carried_across_imagination':True,
                                    'detached_critic_observation_no_grad':True,'activation_checkpoint':not getattr(args,'no_checkpoint',False),
                                    'compiler_enabled':False,'paper_config_unchanged':True},
                  'continuation_checkpoint':str(resume_path) if resume_path else None,
                  'resume_protocol':'Current experiment networks+Adam+counters+RNG restored exactly; real replay/physics/history/sampler rebuilt online, not bit-exact replay continuation' if resume_path else None,
                  'native_physics_grouping':'at most16 exact-mesh groups concurrently, allocation proportional sqrt(object frames), redrawn every1000 iterations',
                  'batching':'WM minibatches sample groups proportional allocated worlds; Actor/critic gradient accumulation preserves global effective batch',
                  'TACO_activity_scope':'available IK clips are bimanual; do not fabricate single-hand examples to mimic all-source 50/50 allocation',
                  'replay_on_redraw':'at object redraw, previous exact context/replay archived and new measured buffer populated; no mixed-scene windows',
                  'snapshot_policy':'networks/optimizers/RNG/counters and coverage each100 iterations; full physics/replay snapshots each1000',
                  'no_object_assistance':True,'numerical_capacity':{'nconmax':512,'njmax':2048,'epa_horizon_edges':EPA_HORIZON_EDGES,
                  'overflow_policy':'reject invalid transition, save failing world inputs, and stop run; warnings remain enabled'}}
        (self.out/'contract.json').write_text(json.dumps(contract,indent=2))
        snapshot_sources(ROOT,self.out)
        allocation=self.resume_state['groups'] if self.resume_state is not None else None
        self.redraw(allocation);self.timing['initialization']=time.perf_counter()-self.start;self.emit('initialized')
        if self.resume_state is not None:self.restore_learned(resume_path)

    def protocol(self,index):
        if index in self.cache:p=self.cache.pop(index);self.cache[index]=p;return p
        p=MultiClipProtocol(self.rows[index]['directory'],self.device)
        if getattr(self.args,'compile_fk',False):compile_fk(p)
        self.cache[index]=p
        # Active protocols are retained by worlds; evict only this LRU lookup.
        while len(self.cache)>getattr(self,'max_groups',16)+4:self.cache.popitem(last=False)
        return p
    def bind(self,g,clock=None):
        p=g.p
        p.set_context(p.frame_clip[clock.long()] if clock is not None else g.env.clip_ids)
        self.p=p;self.world.protocol=p;self.actor.protocol=p;self.ema.protocol=p
        return p
    def amp(self):return torch.autocast('cuda',dtype=torch.bfloat16)
    def emit(self,kind,**extra):
        row={'kind':kind,'elapsed_s':time.perf_counter()-self.start,**self.counts,'objects_exposed':len(self.object_coverage),'reference_branches_exposed':len(self.clip_coverage),**extra}
        self.metrics.append(row)
        with (self.out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        tmp=self.out/'progress.tmp';tmp.write_text(json.dumps(row,indent=2));tmp.replace(self.out/'progress.json')
        (self.out/'timings.json').write_text(json.dumps(dict(self.timing),indent=2));print(json.dumps(row),flush=True)
    def redraw(self,allocation=None):
        begin=time.perf_counter()
        if self.groups:
            # The previous iteration already wrote this complete snapshot.
            # Avoid duplicating ~10GB of replay at every object redraw.
            if not (self.out/('iteration_'+str(self.counts['iterations'])+'.pt')).exists():
                self.save('before_redraw_'+str(self.counts['iterations']),full=True)
            self.groups=[];gc.collect();torch.cuda.empty_cache()
        weights=np.array([r['weight'] for r in self.rows],float);weights/=weights.sum()
        k=min(self.max_groups,len(self.rows))
        # Coverage-first weighted draws ensure "full corpus" does not quietly
        # mean a probabilistic subset of objects over a finite training budget.
        unseen=np.array([i for i in range(len(self.rows)) if i not in self.object_coverage],dtype=int)
        if len(unseen):
            nw=min(k,len(unseen));uw=weights[unseen];uw/=uw.sum()
            first=np.random.choice(unseen,nw,replace=False)
            remaining=np.array([i for i in range(len(self.rows)) if i not in set(first)],dtype=int)
            rw=weights[remaining];rw/=rw.sum()
            chosen=np.r_[first,np.random.choice(remaining,k-nw,replace=False)] if nw<k else first
        else:chosen=np.random.choice(len(self.rows),k,replace=False)
        local=weights[chosen];local/=local.sum()
        # Four worlds per group minimum ensures all four exploration blocks.
        counts=np.full(k,4);remaining=self.total_envs-4*k
        scaled=remaining*local;counts+=np.floor(scaled).astype(int)
        for j in np.argsort(-(scaled-np.floor(scaled)))[:self.total_envs-counts.sum()]:counts[j]+=1
        if allocation is not None:
            chosen=np.array([row['object_index'] for row in allocation],dtype=int)
            counts=np.array([row['worlds'] for row in allocation],dtype=int)
            if counts.sum()!=self.total_envs:raise ValueError('Continuation environment allocation changed')
        self.groups=[]
        for index,n in zip(chosen,counts):
            p=self.protocol(int(index));env=MultiClipWorlds(p,int(n));p.set_context(env.clip_ids)
            env.failure_directory=self.out/'physics_failures'/str(int(index))
            env.failure_context={'object_index':int(index),'object_id':self.rows[int(index)]['object_id'],
                                 'reference_directory':self.rows[int(index)]['directory']}
            replay=VectorReplay(self.replay_capacity,int(n))
            history=p.noisy_hand_frame(env.state(),env.memory['action1'])[:,:,None].repeat(1,1,10,1)
            # Explicit outer 50% uniform selection below. Do not combine it
            # with the sampler's own 50% explore and accidentally get75%.
            sampler=ReturnSampler(ReturnSamplerCfg(explore=0.),math.ceil(p.frames/60),p.frames,int(n),max_step_reward=8.2/60.,device=self.device)
            g=SimpleNamespace(index=int(index),p=p,env=env,replay=replay,history=history,sampler=sampler,probability=sampler._distribution(),n=int(n))
            self.groups.append(g);self.object_coverage.add(int(index))
        self.probabilities=np.array([g.n for g in self.groups],float)/self.total_envs
        self.timing['object_scene_redraw']+=time.perf_counter()-begin
        self.emit('objects_redrawn',allocation=[{'object':self.rows[g.index]['object_id'],'worlds':g.n,'clips':self.rows[g.index]['clips']} for g in self.groups])

    @torch.no_grad()
    def collect(self,steps):
        begin=time.perf_counter()
        for group_i,g in enumerate(self.groups):
            p=self.bind(g)
            for _ in range(steps):
                p.set_context(g.env.clip_ids)
                s=g.env.state();clock=g.env.clock.clone();memory={k:v.clone() for k,v in g.env.memory.items()}
                with self.amp():raw=self.actor(p.actor_observation(s,clock,g.history))
                ns,action,target,clock=g.env.step(raw,True)
                r,_=reward(p,s,ns,clock,memory,g.env.memory);done=termination(p,ns,clock,False)
                end=clock>=p.cap(clock);distribution=g.sampler.record(clock,r,done&~end,end,torch.zeros_like(done))
                if distribution is not None:g.probability=distribution
                g.replay.append(s,ns,action,target,memory,r,clock,done,g.env.sigma)
                self.counts['real_transitions']+=g.n
                for clip in g.env.clip_ids.unique().tolist():self.clip_coverage.add((g.index,int(clip)))
                frame=p.noisy_hand_frame(ns,g.env.memory['action1']);g.history=torch.cat((g.history[:,:,1:],frame[:,:,None]),2)
                if done.any():
                    ids=done.nonzero().flatten()
                    # Uniform clip/frame resets preserve corpus proportions;
                    # prioritized half selects low-return absolute 1s bins.
                    _,frames=p.sample_reset(ids)
                    focus=torch.rand(len(ids),device=self.device)>=.5
                    if focus.any():
                        bin_id=torch.multinomial(g.probability,int(focus.sum()),replacement=True)
                        frames[focus]=(bin_id*60+torch.randint(60,(len(bin_id),),device=self.device)).clamp(max=p.frames-1)
                    g.env.assign_random_clips(ids,frames)
                    g.history[ids]=p.noisy_hand_frame(g.env.state()[ids],g.env.memory['action1'][ids])[:,:,None].repeat(1,1,10,1)
            p.set_context(None)
            if steps>=32:self.emit('initial_collection_group',completed_groups=group_i+1,total_groups=len(self.groups),object_id=self.rows[g.index]['object_id'])
        torch.cuda.synchronize();self.timing['real_collection']+=time.perf_counter()-begin

    def sample(self,g,batch,H,past=0,real=False):
        result=g.replay.sample(batch,H,past=past,recent=min(200,g.replay.written) if real else None,max_sigma=.2 if real else None,device=self.device)
        self.bind(g,result['clock'][:,0]);return result
    def step_optimizer(self,opt,parameters):
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);opt.step();return float(norm)
    @torch.no_grad()
    def normalize(self):
        values=[];deltas=[]
        for g in self.groups:
            b=self.sample(g,max(32,int(2048*g.n/self.total_envs)),1)
            with self.amp():x=self.world.raw_features(b['state'][:,0],b['target'][:,0])
            values.append(x.float());deltas.append(g.p.measured_delta(b['state'][:,0],b['next_state'][:,0]))
        x=torch.cat(values);d=torch.cat(deltas)
        self.world.input_mean.copy_(x.mean(0));self.world.input_std.copy_(x.std(0).clamp_min(.01))
        floor=d.new_full((124,),.001);floor[56:112]=.05;floor[118:]=.02
        self.world.output_scale.copy_(torch.maximum(d.std(0),floor))
    def wm_update(self):
        begin=time.perf_counter();self.world.requires_grad_(True);total=0.
        for batch_index in range(self.wm_batches):
            g=self.groups[np.random.choice(len(self.groups),p=self.probabilities)]
            b=self.sample(g,self.wm_batch,8);pred=b['state'][:,0];loss=0.
            for t in range(8):
                with self.amp():pred=self.world(pred,b['target'][:,t])
                loss=loss+self.world.loss(pred,b['next_state'][:,t])/8
            if not torch.isfinite(loss):raise FloatingPointError('Full-TACO world loss nonfinite')
            self.wo.zero_grad(set_to_none=True);loss.backward();self.step_optimizer(self.wo,self.world.parameters())
            total+=float(loss.detach())/self.wm_batches;self.counts['wm_updates']+=1
            if self.counts['iterations']==0:
                self.emit('world_batch_preflight',completed_batches=batch_index+1,total_batches=self.wm_batches,
                          optimization_elapsed_s=time.perf_counter()-begin)
        torch.cuda.synchronize();self.timing['world_optimization']+=time.perf_counter()-begin;return total

    def history(self,g,b):
        s=b['history_state'];a=b['history_action'];B,T=s.shape[:2]
        self.bind(g,b['clock'][:,0].repeat_interleave(T))
        h=g.p.noisy_hand_frame(s.reshape(-1,125),a.reshape(-1,2,28)).reshape(B,T,2,97).transpose(1,2)
        self.bind(g,b['clock'][:,0]);return h.detach()
    def critic_fit(self,datasets):
        total_n=sum(len(x[0]) for x in datasets);loss_sum=0.
        self.critic.requires_grad_(True)
        for _ in range(5):
            permutations=[torch.randperm(len(x),device=self.device).tensor_split(4) for x,y in datasets]
            for mi in range(4):
                self.co.zero_grad(set_to_none=True);mini_n=sum(len(z[mi]) for z in permutations)
                for (x,y),perm in zip(datasets,permutations):
                    idx=perm[mi]
                    if not len(idx):continue
                    with self.amp():v=self.critic(x[idx])
                    loss=(v-y[idx]).square().mean()
                    if not torch.isfinite(loss):raise FloatingPointError('Full-TACO value loss nonfinite')
                    (loss*len(idx)/mini_n).backward();loss_sum+=float(loss.detach())*len(idx)/total_n/5
                self.step_optimizer(self.co,self.critic.parameters());self.counts['critic_updates']+=1
        return loss_sum
    def batch_allocation(self,total):
        counts=np.floor(self.probabilities*total).astype(int)
        for j in np.argsort(-(self.probabilities*total-counts))[:total-counts.sum()]:counts[j]+=1
        return counts
    def actor_update(self):
        begin=time.perf_counter();self.world.requires_grad_(False);self.critic.requires_grad_(False);self.ao.zero_grad(set_to_none=True)
        total=0.;imagined=[]
        for group_index,(g,n) in enumerate(zip(self.groups,self.batch_allocation(self.actor_starts))):
            if not n:continue
            b=self.sample(g,int(n),1,past=9);s=b['state'][:,0].detach();clock=b['clock'][:,0];memory=b['memory'];history=self.history(g,b)
            ret=0.;alive=torch.ones(n,device=self.device);obs=[];rr=[];dd=[]
            # Capture this protocol/clip context in every checkpointed closure;
            # other groups MUST NOT change it before this group's backward.
            p=g.p;clip_context=p.context.clone()
            currentkin=p.kinematics(s)
            def step(s,c,h,mt,mv,m1,m2,*kin):
                self.bind(g);p.set_context(clip_context)
                mem={'target':mt,'velocity':mv,'action1':m1,'action2':m2}
                with self.amp():raw=self.actor(p.actor_observation(s,c,h,kin))
                target,nm=p.controller.step(p.ref_qpos[c].reshape(-1,2,28),raw,mem)
                with self.amp():ns=self.world(s,target,kin)
                newkin=p.kinematics(ns)
                r,_=reward(p,s,ns,c,mem,nm,kin=newkin);d=termination(p,ns,c,True,kin=newkin)
                with torch.no_grad():criticobs=p.critic_observation(s,c,kin)
                return ns,nm['target'],nm['velocity'],nm['action1'],nm['action2'],r,d,criticobs,*newkin
            for t in range(self.H):
                inputs=(s,clock,history,memory['target'],memory['velocity'],memory['action1'],memory['action2'],*currentkin)
                values=step(*inputs) if getattr(self.args,'no_checkpoint',False) else checkpoint(step,*inputs,use_reentrant=False)
                ns,mt,mv,m1,m2,r,d,criticobs,*newkin=values
                obs.append(criticobs);rr.append(r.detach());dd.append(d.detach())
                ret=ret+C.gamma**t*alive*r;alive=alive*(1-d)
                s=ns;clock=p.advance(clock);memory={'target':mt,'velocity':mv,'action1':m1,'action2':m2}
                history=torch.cat((history[:,:,1:],p.noisy_hand_frame(s,m1,kin=newkin)[:,:,None]),2)
                currentkin=tuple(newkin)
            endobs=p.critic_observation(s,clock,kin=currentkin)
            with self.amp():endvalue=self.critic(endobs)
            loss=-(ret+C.gamma**self.H*alive*endvalue).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Full-TACO actor loss nonfinite')
            (loss*n/self.actor_starts).backward();total+=float(loss.detach())*n/self.actor_starts
            with torch.no_grad(),self.amp():
                values=torch.stack([self.critic(x) for x in obs]);last=self.critic(endobs.detach())
                target=gae(values,last,torch.stack(rr),torch.stack(dd))
            imagined.append((torch.cat(obs).detach(),target.flatten().detach()))
            if self.counts['iterations']==0 or self.counts['actor_updates']==0:
                self.emit('actor_group_preflight',completed_groups=group_index+1,total_groups=len(self.groups),
                          bptt_elapsed_s=time.perf_counter()-begin)
        norm=self.step_optimizer(self.ao,self.actor.parameters());ema_update(self.ema,self.actor)
        self.counts['actor_updates']+=1;torch.cuda.synchronize();self.timing['actor_bptt']+=time.perf_counter()-begin
        begin=time.perf_counter();ci=self.critic_fit(imagined);del imagined
        real=[]
        for g,n in zip(self.groups,self.batch_allocation(self.real_batch)):
            if not n:continue
            b=self.sample(g,int(n),16,real=True);B,H=b['state'].shape[:2];p=g.p
            with torch.no_grad():
                self.bind(g,b['clock'].flatten())
                ro=p.critic_observation(b['state'].reshape(-1,125),b['clock'].flatten()).reshape(B,H,-1)
                self.bind(g,b['clock'][:,-1])
                end=p.critic_observation(b['next_state'][:,-1],p.advance(b['clock'][:,-1]))
                with self.amp():v=self.critic(ro).T;last=self.critic(end)
                returns=gae(v,last,b['reward'].T,b['done'].float().T)
            real.append((ro.reshape(-1,p.critic_dim),returns.T.flatten()))
        cr=self.critic_fit(real);torch.cuda.synchronize();self.timing['critic_optimization']+=time.perf_counter()-begin
        return total,norm,ci,cr

    def save(self,label,full=False):
        begin=time.perf_counter()
        learned=lambda m:{k:v for k,v in m.state_dict().items() if not k.startswith('protocol.')}
        state={'world':learned(self.world),'actor':learned(self.actor),'critic':self.critic.state_dict(),'ema':learned(self.ema),
               'optimizers':[self.wo.state_dict(),self.ao.state_dict(),self.co.state_dict()],
               'counts':dict(self.counts),'config':config_dict(),'args':vars(self.args),'manifest_sha256':self.manifest_hash,
               'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state(),'rng_numpy':np.random.get_state(),'rng_python':random.getstate(),
               'object_coverage':sorted(self.object_coverage),'clip_coverage':sorted(self.clip_coverage),
               'groups':[{'object_index':g.index,'worlds':g.n} for g in self.groups],'replay_snapshot':None}
        if full:
            snapshot=self.out/'snapshots'/label;snapshot.mkdir(parents=True,exist_ok=True)
            for g in self.groups:
                data={'replay':g.replay.__dict__,'qpos':g.env.qpos.detach().cpu(),'qvel':g.env.qvel.detach().cpu(),
                      'qacc_warmstart':wp_to_cpu(g.env.data.qacc_warmstart),'time':wp_to_cpu(g.env.data.time),
                      'clock':g.env.clock.cpu(),'clip_ids':g.env.clip_ids.cpu(),'history':g.history.cpu(),
                      'noise':g.env.noise.cpu(),'memory':{k:v.cpu() for k,v in g.env.memory.items()},'sampler':{k:v for k,v in g.sampler.__dict__.items() if k!='cfg'}}
                torch.save(data,snapshot/(str(g.index)+'.pt'))
            state['replay_snapshot']=str(snapshot)
        tmp=self.out/(label+'.tmp');torch.save(state,tmp);tmp.replace(self.out/(label+'.pt'))
        self.timing['checkpoint']=self.timing['checkpoint']+time.perf_counter()-begin
    def restore_learned(self,path):
        state=self.resume_state
        for key,module in [('world',self.world),('actor',self.actor),('ema',self.ema)]:
            result=module.load_state_dict(state[key],strict=False)
            if result.unexpected_keys or any(not k.startswith('protocol.') for k in result.missing_keys):raise ValueError(str(result))
        self.critic.load_state_dict(state['critic'],strict=True)
        for optimizer,value in zip([self.wo,self.ao,self.co],state['optimizers']):optimizer.load_state_dict(value)
        self.counts=dict(state['counts']);self.object_coverage=set(state['object_coverage'])
        self.clip_coverage=set(tuple(x) for x in state['clip_coverage'])
        torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state(state['rng_cuda'])
        np.random.set_state(state['rng_numpy']);random.setstate(state['rng_python'])
        self.resume_state=None
        old_metrics=Path(path).parent/'metrics.jsonl'
        if old_metrics.exists():
            previous=[json.loads(line) for line in old_metrics.read_text().splitlines()]
            previous=[r for r in previous if r.get('iterations',0)<=self.counts['iterations'] and
                      r.get('kind') in ['world_only_warmup','joint_update','physical_evaluation']]
            self.metrics=previous+self.metrics
            (self.out/'prior_metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in previous))
            self.curves()
        self.emit('execution_handover_restored',checkpoint=str(path),replay_rebuilt=True,
                  optimizer_states_preserved=True,world_normalization_preserved=True,
                  bit_exact_simulation_continuation=False)
    def curves(self):
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(2,3,figsize=(13,7))
        for key,plot in zip(['world_loss','actor_loss','critic_imagined_loss','critic_real_loss','objects_exposed','reference_branches_exposed'],ax.flat):
            rows=[r for r in self.metrics if key in r]
            if rows:plot.plot([r['iterations'] for r in rows],[r[key] for r in rows])
            plot.set_title(key)
        fig.tight_layout();fig.savefig(self.out/'curves.png',dpi=140);plt.close(fig)
    @torch.no_grad()
    def evaluate(self,label):
        from protocol import Protocol
        from evaluate import execute
        folder=self.out/'evaluation'/label;folder.mkdir(parents=True,exist_ok=True);result=[]
        saved_cpu=torch.get_rng_state();saved_cuda=torch.cuda.get_rng_state();saved_np=np.random.get_state();saved_py=random.getstate()
        begin=time.perf_counter()
        for i,path in enumerate(self.panel):
            p=Protocol(path,self.device);self.ema.protocol=p
            arrays,metrics=execute(p,self.ema);np.savez_compressed(folder/(str(i)+'.npz'),**arrays)
            result.append({'directory':path,'metrics':metrics})
        (folder/'metrics.json').write_text(json.dumps(result,indent=2))
        torch.set_rng_state(saved_cpu);torch.cuda.set_rng_state(saved_cuda);np.random.set_state(saved_np);random.setstate(saved_py)
        self.timing['physical_evaluation']+=time.perf_counter()-begin
        self.emit('physical_evaluation',label=label,cases=len(result),successes=sum(int(x['metrics']['SRMT_reimplemented']) for x in result),
                  mean_object_position_m=float(np.mean([x['metrics']['object_position_mean_m'] for x in result])),scope='fixed training-set panel, no heldout generalization claim')
    def run(self):
        self.collect(64)
        if not getattr(self.args,'resume',None):self.normalize()
        self.save('continuation_initial' if getattr(self.args,'resume',None) else 'initial')
        warmup=2 if self.args.smoke else 200
        warmup_pending=self.counts['iterations']<warmup
        for _ in range(max(0,warmup-self.counts['iterations'])):
            i=self.counts['iterations'];self.collect(1 if i%3==2 else 2);wl=self.wm_update();self.counts['iterations']+=1
            self.emit('world_only_warmup',world_loss=wl)
            if self.counts['iterations']%100==0:self.save('latest');self.curves()
        if warmup_pending:
            self.save('world_warmup',full=not self.args.smoke)
            if not self.args.smoke:self.evaluate('initial_before_bptt')
        end=warmup+1 if self.args.smoke else C.iterations
        while self.counts['iterations']<end:
            i=self.counts['iterations']
            if i and i%1000==0:self.redraw();self.collect(64)
            self.collect(1 if i%3==2 else 2);wl=self.wm_update();al,grad,ci,cr=self.actor_update();self.counts['iterations']+=1
            iteration=self.counts['iterations']
            lr=C.lr*(C.lr_final_fraction+(1-C.lr_final_fraction)*.5*(1+math.cos(math.pi*min(iteration/C.lr_decay_iterations,1))))
            for opt in [self.wo,self.ao,self.co]:
                for pg in opt.param_groups:pg['lr']=lr
            self.emit('joint_update',world_loss=wl,actor_loss=al,actor_grad_norm=grad,critic_imagined_loss=ci,critic_real_loss=cr,lr=lr)
            if iteration%100==0:self.save('latest');self.curves()
            if iteration%1000==0:self.save('iteration_'+str(iteration),full=True);self.evaluate('iteration_'+str(iteration))
        self.save('final',full=not self.args.smoke);self.curves();self.emit('complete',timing_seconds=dict(self.timing))
    def paper_preflight(self):
        if self.args.smoke:raise ValueError('Cannot call a reduced smoke run a paper preflight')
        assert sum(g.n for g in self.groups)==4096 and self.wm_batch==2048 and self.wm_batches==16 and self.actor_starts==4096 and self.H==24
        self.collect(64);self.normalize();self.save('initial')
        wl=self.wm_update();al,grad,ci,cr=self.actor_update();self.counts['iterations']=1
        self.emit('full_corpus_paper_preflight_passed',world_loss=wl,actor_loss=al,actor_grad_norm=grad,
                  critic_imagined_loss=ci,critic_real_loss=cr,active_mesh_groups=len(self.groups),
                  physical_environment_total=sum(g.n for g in self.groups),
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        self.save('paper_preflight');self.curves()

def wp_to_cpu(array):
    import warp as wp
    return wp.to_torch(array).detach().cpu().clone()

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--name',required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--smoke',action='store_true');p.add_argument('--paper-preflight',action='store_true');p.add_argument('--compile-fk',action='store_true');p.add_argument('--no-checkpoint',action='store_true');p.add_argument('--resume',type=Path);a=p.parse_args();e=None
    if a.compile_fk:raise ValueError('Compiled FK failed bf16 H24 numerical parity; disabled for training')
    try:
        e=FullTrainer(a)
        if a.paper_preflight:e.paper_preflight()
        else:e.run()
    except BaseException as error:
        if e is not None:
            e.counts['rejected_physics_transitions']+=getattr(error,'rejected_transitions',0)
            (e.out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc(),'counts':e.counts},indent=2))
            try:
                e.curves()
                e.save('failure')
            except Exception:pass
        raise
if __name__=='__main__':main()
