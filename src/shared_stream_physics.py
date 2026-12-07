"""Same per-object native graphs, one Torch stream and one overflow read."""
import torch,warp as wp
from paper_config import PAPER as C

@torch.no_grad()
def step_groups(groups,raw,explore=True,streams=None):
    prepared=[];offset=0
    for g in groups:
        e=g.env;p=g.p;p.set_context(e.clip_ids);a=raw[offset:offset+g.n];offset+=g.n
        # Keep original per-group AR RNG calls/shape/order exactly.
        if explore:
            e.noise=C.noise_rho*e.noise+(1-C.noise_rho**2)**.5*torch.randn_like(e.noise)
            scale=torch.ones_like(e.noise);scale[...,6:]=C.finger_noise_scale
            a=a+e.sigma[:,None,None]*e.noise*scale
        a=a*p.ref_active[None,:,None];target,memory=p.controller.step(p.ref_qpos[e.clock].reshape(-1,2,28),a,e.memory)
        before=(e.qpos.clone(),e.qvel.clone()) if e.failure_directory is not None else (None,None)
        e.ctrl.copy_(target.flatten(1)[:,p.act_qindex]);prepared.append((g,a,target,memory,before,e.clock.clone()))
    # All control/reset writes and every native graph execute on the SAME
    # ordered stream. No cross-device barrier and no asynchronous learner.
    parent=torch.cuda.current_stream(raw.device)
    if streams:
        # Distinct objects own distinct native arrays. All ctrl/reset writes
        # precede every worker; every worker completes before state/overflow
        # reads. The learner still sees one synchronous4096-world step.
        for worker in streams:worker.wait_stream(parent)
        for i,(g,*_) in enumerate(prepared):
            if g.env.capture is None:raise RuntimeError('Concurrent stepping requires captured native substeps')
            with wp.ScopedStream(wp.stream_from_torch(streams[i%len(streams)])):wp.capture_launch(g.env.capture)
        for worker in streams:parent.wait_stream(worker)
    else:
        with wp.ScopedStream(wp.stream_from_torch(parent)):
            for g,*_ in prepared:
                if g.env.capture is None:raise RuntimeError('Shared stepping requires validated captured native substeps')
                wp.capture_launch(g.env.capture)
    flags=torch.cat([wp.to_torch(g.env.data.overflow) for g in groups])
    if bool((flags!=0).any()):
        offset=0
        for g,a,target,memory,before,clock in prepared:
            e=g.env
            if bool((flags[offset:offset+g.n]!=0).any()):e.check_overflow('shared_stream_control_step',a,target,*before)
            offset+=g.n
        raise RuntimeError('Unidentified shared-stream overflow; reject complete vector transition')
    results=[]
    for g,a,target,memory,before,clock in prepared:
        e=g.env;e.memory=memory;state=e.state();e.clock=g.p.advance(clock);results.append((state,a,target,clock))
    if not torch.isfinite(torch.cat([r[0] for r in results])).all():raise FloatingPointError('Nonfinite real native transition; reject before replay')
    return results
