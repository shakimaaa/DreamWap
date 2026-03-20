import cv2
from legged_gym import LEGGED_GYM_ROOT_DIR
import os

from legged_gym.envs import *
from legged_gym.utils import  get_args, task_registry, Logger

from rsl_rl.runners import DWQOnPolicyRunner
from rsl_rl.modules import ActorCriticDWQ
from legged_gym.utils.helpers import class_to_dict

import torch
from datetime import datetime
import copy

class Policy(torch.nn.Module):
    def __init__(self,
                 state_estimator,
                 est,
                 latent_mu,
                 actor,
                 num_proprio_obs):
        super(Policy, self).__init__()
        self.state_estimator = state_estimator
        self.est = est
        self.latent_mu = latent_mu
        self.actor = actor
        self.num_proprio_obs = num_proprio_obs
    
    def forward(self, obs):
        current_obs = obs[:,-self.num_proprio_obs:]
        encode = self.state_estimator(obs)
        est = self.est(encode)
        latent = self.latent_mu(encode)
        output = self.actor(torch.cat((est, latent, current_obs),-1))
        return output

    def export(self, path, policy_name):
        path = os.path.join(path, policy_name)
        self.to("cpu")
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)  

def get_load_path(root, load_run=-1, checkpoint=-1):
    try:
        runs = os.listdir(root)
        runs.sort()
        if "exported" in runs:
            runs.remove("exported")
        last_run = os.path.join(root, runs[-1])
    except:
        raise ValueError("No runs in this directory: " + root)
    if load_run == -1:
        load_run = last_run
    else:
        load_run = os.path.join(root, load_run)

    if checkpoint == -1:
        models = [file for file in os.listdir(load_run) if "model" in file]
        models.sort(key=lambda m: "{0:0>15}".format(m))
        model = models[-1]
    else:
        model = "model_{}.pt".format(checkpoint)

    load_path = os.path.join(load_run, model)
    return load_path, load_run
  
def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    
    train_cfg_dict = class_to_dict(train_cfg)
    policy_cfg = train_cfg_dict["policy"]

    num_proprio_obs = env_cfg.env.num_proprio_obs
    num_privileged_obs = env_cfg.env.single_num_privileged_obs
    num_terrain_obs = env_cfg.env.num_terrain_obs
    state_estimator_output_dims = sum(policy_cfg["state_estimator_output_dims"])
    latent_output_dims = policy_cfg["latent_output_dims"]

    num_actor_obs = (num_proprio_obs + state_estimator_output_dims + latent_output_dims) 
    num_critic_obs = num_privileged_obs + num_terrain_obs
        
    actor_critic_class = eval(train_cfg_dict["runner"]["policy_class_name"]) # ActorCriticDWQ        
    actor_critic: ActorCriticDWQ = actor_critic_class( num_actor_obs=num_actor_obs,
                                                    num_critic_obs=num_critic_obs,
                                                    num_actions=env_cfg.env.num_actions,
                                                    state_estimator_input_dims = num_proprio_obs * env_cfg.env.actor_obs_hist_steps,
                                                    auto_encoder_output_dims = num_proprio_obs,
                                                    **policy_cfg)
    
    # load policy
    log_root_encoder = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported_data')
    model_path, load_run = get_load_path(log_root_encoder, load_run=args.load_run, checkpoint=args.checkpoint)
    print("Load model from:", model_path)
    loaded_dict = torch.load(model_path)
    actor_critic.load_state_dict(loaded_dict["model_state_dict"])

    policy = Policy(actor_critic.state_estimator.encoder,
                    actor_critic.state_estimator.estimation,
                    actor_critic.state_estimator.latent_mu,
                    actor_critic.actor,
                    num_proprio_obs)

    current_date_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', 
                            train_cfg.runner.experiment_name, 'exported_policies',
                            current_date_time)
        policy_name = 'policy_dwq.jit'
        os.makedirs(path, exist_ok=True)
        policy.export(path,policy_name)
        print('Exported policy as jit script to: ', path)

if __name__ == '__main__':
    EXPORT_POLICY = True
    args = get_args()
    if args.load_run is None:
        args.load_run = -1
    if args.checkpoint is None:
        args.checkpoint = -1
    play(args)