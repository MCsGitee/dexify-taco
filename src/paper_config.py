"""Values explicitly reported in Dexify arXiv:2611.41056v1, Tables 8/9/E.1.

Absent details are recorded in IMPLEMENTATION_CHOICES, never called paper values.
Smoke tests may reduce batch/environment counts but cannot mutate PAPER.
"""
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class PaperConfig:
    physics_hz:int=240
    control_hz:int=60
    num_envs:int=4096
    solver_iterations:int=100
    ls_iterations:int=50
    condim:int=3
    impratio:float=10.
    wrist_pd_hz:float=5.
    wrist_force:float=100.
    wrist_torque:float=12.
    wrist_lpf_hz:float=5.
    finger_lpf_hz:float=8.
    wrist_vmax:float=3.
    wrist_amax:float=20.
    wrist_wmax:float=6.
    wrist_alphamax:float=50.
    finger_torque_multiplier:float=1. # Sharpa E.1/E.2 real-limit setting
    wm_hidden:tuple=(2048,2048,2048)
    wm_horizon:int=8
    wm_batch:int=2048
    wm_batches:int=16
    replay_steps:int=1000
    wm_warmup_iterations:int=200
    actor_hidden:tuple=(2048,1024,512,256)
    goal_latent:int=32
    history:int=10
    goal_frames:int=10
    actor_points:int=64
    point_hidden:tuple=(64,128,128)
    local_probe_shape:tuple=(3,3,3)
    local_probe_spacing:float=.015
    other_hand_summary:int=64
    actor_horizon:int=24
    actor_starts:int=4096
    weight_ema:float=.9995
    critic_hidden:tuple=(256,128)
    gamma:float=.99
    gae_lambda:float=.95
    critic_epochs:int=5
    critic_minibatches:int=4
    real_critic_batch:int=2048
    real_critic_horizon:int=16
    recent_real_steps:int=200
    return_filter_max_sigma:float=.2
    object_points:int=128
    object_code_dim:int=16
    hand_geometry_points:int=23
    scene_object_points:int=16
    contact_band:tuple=(-.05,.10)
    scene_band:tuple=(-.02,.30)
    noise_levels:tuple=(0.,.2,.4,.6)
    noise_rho:float=.8
    finger_noise_scale:float=2.2
    lr:float=2e-4
    lr_final_fraction:float=.03
    lr_decay_iterations:int=250000
    actor_betas:tuple=(.9,.95)
    updates_per_vector_step:float=.6
    iterations:int=40000
    precision:str='bf16'
    reward_pcd:float=1.
    sigma_pcd:float=.0548
    reward_rotation:float=2.
    reward_velocity:float=1.
    sigma_obj_v:float=.2
    sigma_obj_w:float=1.5
    sigma_wrist_v:float=.15
    sigma_wrist_w:float=1.
    reward_interaction:float=.3
    sigma_interaction:float=.01
    reward_wrist_pos:float=.15
    reward_wrist_rot:float=.15
    reward_tip:float=.3
    sigma_tip:float=.0387
    reward_bc:float=.3
    bc_kappa:float=250.
    penalty_action:float=-.01
    penalty_rate:float=-.1
    penalty_wrist_rate:float=-10.
    penalty_jerk:float=-3.
    termination_penalty:float=0.
    reset_bin_seconds:float=1.
    uniform_reset_fraction:float=.5
    objects_redraw_iterations:int=1000

PAPER=PaperConfig()
IMPLEMENTATION_CHOICES={
 'object_code_point_mlp':[64,128,128],
 'object_code_fusion_mlp':[128,64],
 'local_probe_mlp':[64,32],
 'other_hand_summary_mlp':[128,64],
 'other_hand_summary_input':'complete canonical observation: history+future+current_reference+raw_cloud+contact+probes, Eq7',
 'critic_target_schedule':'imagined+real TDlambda examples combined, exactly5epochs/4minibatches=20steps; author schedule not published',
 'TACO_activity':'Paper B2: both original human hand motions retained; no contact-inferred parking',
 'TACO_source_allocation':'TACO-only is bimanual; full-source50/50 quota not fabricated from TACO',
 'activity_contact_distance_m':.02,
 'activity_minimum_frames':3,
 'quality_terminal_support_tolerance_m':.01,
 'quality_wrist_step_rad':1.5,
 'support_rest_linear_mps':.01,
 'support_rest_angular_radps':.1,
 'support_merge_height_m':.01,
 'idle_wrist_world_position':{'right':[.8,-.8,1.2],'left':[-.8,-.8,1.2]},
 'actor_activation':'SiLU with LayerNorm, same explicit WM activation; actor activation not specified in PDF',
 'goal_encoder_decoder':'each uses the Table9 hidden-width sequence; split is not specified in PDF',
 'geometry_grid_resolution':128,
 'geometry_gradient':'trilinear SDF values and precomputed local SDF gradient field',
 'termination_object_position_m':.20,
 'termination_fingertip_m':.15,
 'soft_termination_width_m':.02,
 'normalization':'SuperMimic-style cumulative empirical input statistics from fresh real transitions; Eq2 raw state L2, output increment scale1; not an author-released normalization config',
 'observation_noise':'SuperMimic PROPRIO_NOISE_HALF_WIDTHS: joint_pos .01, joint_vel .5, gravity .05, wrist angular .2; hand-relative channel adaptation explicit, object noise unspecified and not invented',
 'hand_link_samples':'17 deterministic physical-link surface points plus actual palm/tip sites; exact point locations absent from PDF',
 'test_scope':'TACO-only reproduction, valid one-object single/bimanual references; all published table8/9 values fixed; full seven-source+EgoHOR dataset unavailable locally',
}

def config_dict():return {'paper':asdict(PAPER),'implementation_choices':IMPLEMENTATION_CHOICES}
