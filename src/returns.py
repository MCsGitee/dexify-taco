"""Generalized advantage / TD(lambda) targets shared by training and evaluation."""
import torch
from paper_config import PAPER as C

def gae(values,last,rewards,dones):
    result=[];advantage=0.;vnext=last
    for t in reversed(range(len(rewards))):
        alive=1-dones[t];delta=rewards[t]+C.gamma*alive*vnext-values[t]
        advantage=delta+C.gamma*C.gae_lambda*alive*advantage
        result.append(advantage+values[t]);vnext=values[t]
    return torch.stack(result[::-1])
