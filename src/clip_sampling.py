"""Exact one-second bins constructed independently for every reference clip."""
import torch

class ClipBins:
    def __init__(self,starts,lengths,device):
        lo=[];hi=[];frame_bin=torch.empty(int((starts+lengths).max()),device=device,dtype=torch.long)
        for start,length in zip(starts.cpu().tolist(),lengths.cpu().tolist()):
            for first in range(start,start+length,60):
                last=min(first+60,start+length);frame_bin[first:last]=len(lo);lo.append(first);hi.append(last)
        self.lower=torch.tensor(lo,device=device,dtype=torch.long)
        self.upper=torch.tensor(hi,device=device,dtype=torch.long)
        self.frame_bin=frame_bin;self.count=len(lo)
    def bins(self,frames):return self.frame_bin[frames.long()]
    def sample(self,count,probability=None):
        if probability is None:chosen=torch.randint(self.count,(count,),device=self.lower.device)
        else:chosen=torch.multinomial(probability,count,replacement=True)
        return self.lower[chosen]+(torch.rand(count,device=self.lower.device)*(self.upper[chosen]-self.lower[chosen])).long()

def make_return_sampler(protocol,n):
    from reset_sampling import ReturnSampler,ReturnSamplerCfg
    class ExactClipReturnSampler(ReturnSampler):
        def _bins(self,frames):return protocol.bins.bins(frames)
    return ExactClipReturnSampler(ReturnSamplerCfg(explore=0.),protocol.bins.count,protocol.frames,n,
                                  max_step_reward=8.2/60.,device=protocol.lower.device)
