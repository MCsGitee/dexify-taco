"""Execution-only compilation; numerical precision and learned modules unchanged."""
import torch
from batched_fk import fk,prepare

def compile_fk(protocol):
    # Compile pure kinematics only, never scene routing or stochastic sampling.
    # The same immutable tree is shared by objects; no tensor-state hash cache.
    if not hasattr(protocol,'_parallel_fk_plan'):protocol._parallel_fk_plan=prepare(protocol)
    function=torch.compile(lambda q,v:fk(protocol,q,v),fullgraph=True,dynamic=True,
                           options={'max_autotune':False,'triton.cudagraphs':False,
                                    'compile_threads':2})
    object.__setattr__(protocol,'_compiled_fk',function)
    return function
