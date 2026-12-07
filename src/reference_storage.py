"""Share immutable per-object references with existing concatenated storage."""
import torch

@torch.no_grad()
def alias_references(trainer):
    p=trainer.packed;released=0;checks=0
    names=['qpos','object_pos','object_quat','mano_wrist_pos','mano_wrist_quat','mano_joints','mano_tips','velocity','object_velocity','object_angular']
    for i in range(len(trainer.rows)):
        local=trainer.protocol(i);offset=int(p.context_offsets_cpu[i])
        for n in names:
            key='ref_'+n;before=getattr(local,key);after=getattr(p,key)[offset:offset+local.frames]
            if before.shape!=after.shape or not torch.equal(before,after):raise RuntimeError('Reference storage alias value mismatch '+str(i)+' '+key)
            if before.untyped_storage().data_ptr()!=after.untyped_storage().data_ptr():released+=before.numel()*before.element_size()
            local._buffers[key]=after;checks+=1
    return {'values_checked_bit_exact':checks,'duplicate_bytes_released':released,'no_precision_change':True,'packed_offsets_unchanged':True}
