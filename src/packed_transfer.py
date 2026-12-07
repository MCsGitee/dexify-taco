"""FP32 packed D2H staging with an event before committing CPU replay."""
import torch
from torch.profiler import record_function as span

class VectorTransfer:
    def __init__(self):self.staging={};self.event=None
    def copy(self,values):
        groups={}
        for name,value in values.items():groups.setdefault(value.dtype,[]).append((name,value.detach()))
        layout={};copies=[]
        with span('exec/replay_copy_enqueue'):
            for dtype,fields in groups.items():
                flat=torch.cat([v.reshape(len(v),-1) for _,v in fields],dim=1).contiguous()
                key=(dtype,tuple(flat.shape));host=self.staging.get(key)
                if host is None:host=torch.empty_like(flat,device='cpu',pin_memory=True);self.staging[key]=host
                host.copy_(flat,non_blocking=True);copies.append((dtype,fields,host,flat))
            if self.event is None:self.event=torch.cuda.Event()
            self.event.record(torch.cuda.current_stream())
        # One wait for all fields; never sample or reuse a pinned slot early.
        with span('exec/host_sync_replay_commit'):self.event.synchronize()
        for dtype,fields,host,flat in copies:
            offset=0
            for name,value in fields:
                width=value[0].numel();layout[name]=host[:,offset:offset+width].reshape(value.shape);offset+=width
        return layout

def append_vector(bank,groups,values):
    if not hasattr(bank,'_vector_transfer'):bank._vector_transfer=VectorTransfer()
    cpu=bank._vector_transfer.copy(values);i=bank.written%bank.steps
    with span('exec/replay_cpu_commit'):
        for name,value in cpu.items():
            if name.startswith('memory/'):bank.memory[name[7:]][i].copy_(value)
            else:getattr(bank,name)[i].copy_(value)
        for group in groups:
            bank.context[i,group.columns]=group.index
            bank.chunks[group.index].append((bank.written,group.columns.clone()))
    # View lifetime ends before the next copy; caller uses it only this step.
    return cpu['done']
