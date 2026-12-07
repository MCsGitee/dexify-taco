"""Cumulative measured-data normalization, as in SuperMimic's empirical norm.

No learned layer is added. Buffers update only from observed real transitions;
frozen imagined model calls never change them. Prediction loss remains Eq2 L2.
"""
import torch

@torch.no_grad()
def update_input_statistics(world,features):
    x=features.detach().float().reshape(-1,features.shape[-1]);n=len(x)
    if not n:return
    mean=x.mean(0);var=x.var(0,unbiased=False)
    old=world.input_count;total=old+n;delta=mean-world.input_mean
    merged=world.input_m2+var*n+delta.square()*old*n/total.clamp_min(1)
    world.input_mean.add_(delta*n/total.clamp_min(1))
    world.input_m2.copy_(merged);world.input_count.copy_(total)
    world.input_std.copy_((merged/total.clamp_min(1)).clamp_min(0).sqrt().clamp_min(.01))
