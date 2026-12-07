"""Project-local MuJoCo-Warp workspace limits, independent of learning recipe.

MuJoCo-Warp 3.17 has no public EPA-horizon allocation option. Its rigid and
flex allocators import a fixed 24-edge value; override those allocation globals
before creating/capturing any worlds. Never edit a shared runtime or mask flags.
"""
EPA_HORIZON_EDGES=256
CONTACTS_PER_WORLD=512
CONSTRAINTS_PER_WORLD=2048

class PhysicsOverflow(RuntimeError):
    def __init__(self,message,rejected_transitions):
        super().__init__(message)
        self.rejected_transitions=int(rejected_transitions)

def configure_epa_workspace():
    import mujoco_warp._src.types as types
    import mujoco_warp._src.collision_convex as convex
    import mujoco_warp._src.collision_flex as flex
    for module in (types,convex,flex):
        if not hasattr(module,'MJ_MAX_EPAHORIZON'):
            raise RuntimeError('Unsupported MuJoCo-Warp EPA allocator: '+module.__name__)
        current=int(module.MJ_MAX_EPAHORIZON)
        if current not in (24,EPA_HORIZON_EDGES):
            raise RuntimeError('Unexpected pre-existing EPA capacity '+str(current))
    for module in (types,convex,flex):module.MJ_MAX_EPAHORIZON=EPA_HORIZON_EDGES
    return {'epa_horizon_edges':EPA_HORIZON_EDGES,'nconmax':CONTACTS_PER_WORLD,
            'njmax':CONSTRAINTS_PER_WORLD,'overflow_flags_enabled':True,
            'override_scope':'this Python process only; no installed package edited'}
