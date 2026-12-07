"""Paper-derived WM, mirrored shared Actor, object PointNet and joint Critic."""
import copy
import torch
from torch import nn
from paper_config import PAPER as C,IMPLEMENTATION_CHOICES as I

def mlp(n,hidden,out,layernorm=True):
    layers=[]
    for h in hidden:
        layers.append(nn.Linear(n,h))
        if layernorm:layers.append(nn.LayerNorm(h))
        layers.append(nn.SiLU());n=h
    return nn.Sequential(*layers,nn.Linear(n,out))

class PointNet(nn.Module):
    def __init__(self,input_dim,hidden):
        super().__init__();layers=[];n=input_dim
        for h in hidden:layers.extend((nn.Linear(n,h),nn.SiLU()));n=h
        self.net=nn.Sequential(*layers)
    def forward(self,x):return self.net(x).amax(-2)

class ObjectCode(nn.Module):
    def __init__(self):
        super().__init__();self.points=PointNet(3,I['object_code_point_mlp'])
        self.fusion=mlp(128+10,I['object_code_fusion_mlp'],C.object_code_dim)
    def forward(self,points,mass_properties):
        return self.fusion(torch.cat((self.points(points),mass_properties),-1))

class GeometryWorld(nn.Module):
    def __init__(self,protocol):
        super().__init__();self.protocol=protocol
        self.object_code=ObjectCode()
        self.net=mlp(protocol.world_input_dim,C.wm_hidden,protocol.prediction_dim)
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('output_scale',torch.ones(protocol.prediction_dim))
        self.register_buffer('input_mean',torch.zeros(protocol.world_input_dim))
        self.register_buffer('input_std',torch.ones(protocol.world_input_dim))
        self.register_buffer('input_m2',torch.zeros(protocol.world_input_dim))
        self.register_buffer('input_count',torch.zeros(()))
    def raw_features(self,state,target,kin=None):
        return self.protocol.world_features(state,target,self.object_code,kin)
    def forward(self,state,target,kin=None):
        if kin is None:kin=self.protocol.kinematics(state)
        x=self.raw_features(state,target,kin)
        delta=self.net((x-self.input_mean)/self.input_std.clamp_min(.01)).float()*self.output_scale
        return self.protocol.apply_delta(state,delta,kin)
    def loss(self,predicted,measured):
        # Per-axis scales, when enabled, live in the current right-wrist frame.
        error=self.protocol.state_error(predicted,measured)
        return error.square().mean()

class SharedHandActor(nn.Module):
    def __init__(self,protocol):
        super().__init__();self.protocol=protocol
        self.points=PointNet(6,C.point_hidden)
        self.probes=mlp(27,I['local_probe_mlp'],32)
        self.goal=mlp(protocol.goal_dim,C.actor_hidden,C.goal_latent)
        # Equation7: summarize the COMPLETE canonical other-hand observation.
        complete=C.history*protocol.hand_frame_dim+protocol.goal_dim+protocol.hand_actions+64*6+protocol.phi_per_hand+6*27
        self.other=mlp(complete,I['other_hand_summary_mlp'][:-1],C.other_hand_summary)
        inp=C.history*protocol.hand_frame_dim+C.goal_latent+protocol.hand_actions+128+6*32+protocol.phi_per_hand+2+C.other_hand_summary
        self.decoder=mlp(inp,C.actor_hidden,protocol.hand_actions)
        nn.init.zeros_(self.decoder[-1].weight);nn.init.zeros_(self.decoder[-1].bias)
    def forward(self,obs):
        # Protocol mirrors ALL left inputs including polar/axial quantities.
        h=obs['history'];shape=h.shape[:-2]
        pcd=self.points(obs['pointcloud'])
        probe=self.probes(obs['probes']).flatten(-2)
        goal=torch.tanh(self.goal(obs['goal']))
        complete=torch.cat((h.flatten(-2),obs['goal'],obs['reference_action'],obs['pointcloud'].flatten(-2),obs['contact'],obs['probes'].flatten(-2)),-1)
        other=self.other(complete.flip(-2))*obs['active'].flip(-1)[...,None]
        identity=torch.eye(2,device=h.device,dtype=h.dtype).expand(*shape[:-1],2,2)
        x=torch.cat((h.flatten(-2),goal,obs['reference_action'],pcd,probe,obs['contact'],identity,other),-1)
        residual=self.decoder(x).float()*self.protocol.mirror_action_sign
        return residual*obs['active'][...,None]

class JointCritic(nn.Module):
    def __init__(self,protocol):
        super().__init__();self.net=mlp(protocol.critic_dim,C.critic_hidden,1)
    def forward(self,obs):return self.net(obs).float().squeeze(-1)

def ema_update(ema,actor):
    with torch.no_grad():
        for dst,src in zip(ema.parameters(),actor.parameters()):dst.lerp_(src,1-C.weight_ema)
