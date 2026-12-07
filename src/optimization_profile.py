"""Separate paper equations from implementation choices inherited from SM."""
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class OptimizationProfile:
    name:str
    state_reduction:str
    time_reduction:str
    gradient_clip_norm:float|None
    value_upper_bound:bool

PROFILES={
 'paper_equations':OptimizationProfile('paper_equations','sum','sum',None,False),
 'sm_reference':OptimizationProfile('sm_reference','mean','mean',1.,True),
 'clip_only':OptimizationProfile('clip_only','sum','sum',1.,False),
 'mean_loss_only':OptimizationProfile('mean_loss_only','mean','mean',None,False),
 'value_cap_only':OptimizationProfile('value_cap_only','sum','sum',None,True),
}

def wm_loss(protocol,predicted,measured,profile):
    error=protocol.state_error(predicted,measured).square()
    return error.sum(-1).mean() if profile.state_reduction=='sum' else error.mean()

def description(profile):return asdict(profile)
