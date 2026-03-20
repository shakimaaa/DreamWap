import pickle
import time
import os
from collections import deque
import statistics
import json
from tqdm import tqdm

import numpy as np
from torch.utils.tensorboard import SummaryWriter
import torch

from rsl_rl.algorithms import DWQPPO
from rsl_rl.modules import ActorCriticDWQ, State_Estimator, Mirror
from rsl_rl.env import VecEnv

class DWQOnPolicyRunner:
    def __init__(self,
                 env: VecEnv,
                 train_cfg,
                 log_dir=None,
                 collect_dir=None,
                 device='cpu'):

        self.cfg=train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        self.max_episode_length = int(self.env.max_episode_length)
        
        self.num_envs = self.env.num_envs
        self.num_proprio_obs = self.env.num_proprio_obs
        num_privileged_obs = self.env.num_privileged_obs
        num_terrain_obs = self.env.num_terrain_obs
        self.state_estimator_output_dims = sum(self.policy_cfg["state_estimator_output_dims"])
        self.latent_output_dims = self.policy_cfg["latent_output_dims"]
        self.auto_encoder_input_dims = self.policy_cfg["auto_encoder_input_dims"]
        
        if self.env.num_privileged_obs is not None:
            self.num_critic_obs =  num_privileged_obs + num_terrain_obs
        else:
            self.num_critic_obs = self.num_proprio_obs

        self.num_actor_obs = (self.num_proprio_obs + self.state_estimator_output_dims + self.latent_output_dims) 
            
        actor_critic_class = eval(self.cfg["policy_class_name"]) # ActorCriticDWQ        
        actor_critic: ActorCriticDWQ = actor_critic_class( num_actor_obs=self.num_actor_obs,
                                                        num_critic_obs=self.num_critic_obs,
                                                        num_actions=self.env.num_actions,
                                                        state_estimator_input_dims = self.num_proprio_obs * self.env.actor_obs_hist_steps,
                                                        auto_encoder_output_dims = self.num_proprio_obs,
                                                        **self.policy_cfg).to(self.device)
        
        alg_class = eval(self.cfg["algorithm_class_name"]) # DWQPPO
        min_std = (
            torch.tensor(self.cfg["min_normalized_std"], device=self.device) *
            (torch.abs(self.env.dof_pos_limits[:, 1] - self.env.dof_pos_limits[:, 0])))
        using_mirror_loss = self.alg_cfg.get("using_mirror_loss", False)
        using_mirror_dup = self.alg_cfg.get("using_mirror_dup", False)
        mirror_obs = None
        mirror_action = None
        if using_mirror_loss | using_mirror_dup:
            mirror_obs = Mirror(self.env.cfg.env.obs_mirror_index, self.env.cfg.env.obs_mirror_signs, len(self.env.cfg.env.obs_mirror_index))
            mirror_action = Mirror(self.env.cfg.env.action_mirror_index, self.env.cfg.env.action_mirror_signs, len(self.env.cfg.env.action_mirror_index))
        self.alg: DWQPPO = alg_class(actor_critic, mirror_obs, mirror_action, device=self.device, min_std=min_std, **self.alg_cfg)
        self.num_steps_per_env = self.cfg["num_steps_per_env"]  #num_steps_per_env means num_transitions_per_env
        self.save_interval = self.cfg["save_interval"]

        # Log
        self.log_dir = log_dir
        self.collect_dir = collect_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.current_collecting_iteration = 0
        self.it = 0
        
        _, _, _ = self.env.reset()
        self.env.episode_length_buf.zero_()
    
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # init storage and model
        self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, [self.num_proprio_obs * self.env.actor_obs_hist_steps], [self.num_critic_obs], [self.env.num_actions], self.num_proprio_obs, self.env.actor_obs_hist_steps)
        # initialize writer
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=int(self.env.max_episode_length))
        proprio_obs = self.env.get_observations()
        privileged_obs = self.env.get_privileged_observations()
        terrain_obs = self.env.get_terrain_observations()
        actor_obs = proprio_obs
        critic_obs = torch.cat((privileged_obs, terrain_obs),dim=-1)
        actor_obs, critic_obs = actor_obs.to(self.device), critic_obs.to(self.device)
        self.train_mode() # switch to train mode (for dropout for example)

        ep_infos = []
        rewtaskbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_task_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        tot_iter = self.current_learning_iteration + num_learning_iterations
        bootstrap = torch.ones(self.env.num_envs,device=self.device,dtype=bool)
        ISbootstrap = self.alg_cfg['bootstrap']
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            self.it = it
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    actions = self.alg.act(proprio_obs, actor_obs, critic_obs, bootstrap, ISbootstrap)
                    proprio_obs, privileged_obs, terrain_obs, rewards_task, dones, infos, reset_env_ids = self.env.step(actions)
                    actor_obs = proprio_obs
                    critic_obs = torch.cat((privileged_obs, terrain_obs),dim=-1)
                    actor_obs, critic_obs, rewards_task, dones = actor_obs.to(self.device), critic_obs.to(self.device), rewards_task.to(self.device), dones.to(self.device)
                    boot_prob = (1.0 - torch.tanh(torch.std(rewards_task)/torch.mean(rewards_task))) * torch.ones_like(rewards_task)
                    boot_rand = torch.randn(self.env.num_envs,device=self.device)
                    bootstrap = boot_prob < boot_rand
                    self.alg.process_env_step(rewards_task, dones, infos, proprio_obs[:, -self.num_proprio_obs:])
                    
                    if self.log_dir is not None:
                        # Book keeping
                        if 'episode' in infos:
                            ep_infos.append(infos['episode'])
                        cur_reward_task_sum += rewards_task
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewtaskbuffer.extend(cur_reward_task_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_task_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                self.alg.compute_returns(critic_obs)
            
            loss_dict = self.alg.update()
            stop = time.time()
            learn_time = stop - start
            if self.log_dir is not None:
                self.log(locals())
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it)))
            ep_infos.clear()
        
        self.current_learning_iteration += num_learning_iterations
        self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration)))

    def save(self, path, infos=None):
        save_dict = {
                    'model_state_dict': self.alg.actor_critic.state_dict(),
                    'optimizer_state_dict': self.alg.optimizer.state_dict(),
                    'iter': self.it,
                    'infos': infos,
                    }
        torch.save(save_dict, path)

    def adjust_state_dict_keys(self,state_dict):
        adjusted_state_dict = {}
        for key, value in state_dict.items():
            # 仅修改特定的键
            if "vel_mu" in key:
                new_key = key.replace("vel_mu", "estimation")
            elif "auto_encoder" in key:
                new_key = key.replace("auto_encoder.mlp", "state_estimator.autoencdoer")
            elif "vel_logvar" in key:
                continue
            else:
                new_key = key
            adjusted_state_dict[new_key] = value
        return adjusted_state_dict    
     
    def load(self, path, load_optimizer=True):
        loaded_dict = torch.load(path)
        adjusted_state_dict = self.adjust_state_dict_keys(loaded_dict['model_state_dict'])
        self.alg.actor_critic.load_state_dict(adjusted_state_dict)
        if load_optimizer:
            try:
                self.alg.optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])
                print("Optimizer state loaded successfully.")
            except KeyError:
                print("Warning: 'optimizer_state_dict' key not found in loaded_dict. Optimizer state not loaded.")
            except ValueError as e:
                print(f"ValueError while loading optimizer state: {e}")
            except Exception as e:
                print(f"An error occurred while loading the optimizer state: {e}")
        self.current_learning_iteration = loaded_dict['iter']
        return loaded_dict['infos']

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        policy =  self.alg.actor_critic.act_inference
        return policy
    
    def train_mode(self):
        self.alg.actor_critic.train()

    def eval_mode(self):
        self.alg.actor_critic.eval()
    
    def log(self, locs, width=120, pad=55):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs['collection_time'] + locs['learn_time']
        iteration_time = locs['collection_time'] + locs['learn_time']

        ep_string = f''
        if locs['ep_infos']:
            for key in locs['ep_infos'][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs['ep_infos']:
                    # handle scalar and zero dimensional tensor infos
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar('Episode/' + key, value, locs['it'])
                ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        mean_std = self.alg.actor_critic.std.mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs['collection_time'] + locs['learn_time']))

        loss_string = f""
        for loss_name, loss_value in locs["loss_dict"].items():
            readable_name = loss_name.replace('_', ' ').title()
            self.writer.add_scalar(f"Loss/{readable_name}", loss_value, locs["it"])
            loss_string += f"{readable_name + ':':>{pad}} {loss_value:.4f}\n"
            
        self.writer.add_scalar('Loss/learning_rate', self.alg.learning_rate, locs['it'])
        self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
        self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
        self.writer.add_scalar('Perf/collection time', locs['collection_time'], locs['it'])
        self.writer.add_scalar('Perf/learning_time', locs['learn_time'], locs['it'])
        if len(locs['rewtaskbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward_task', statistics.mean(locs['rewtaskbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])

        str = f" \033[1m Learning iteration {locs['it']}/{self.current_learning_iteration + locs['num_learning_iterations']} \033[0m "
        
        if len(locs['rewtaskbuffer']) > 0:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          + loss_string +
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewtaskbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n""")
                        #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
                        #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")
        else:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          + loss_string)
                        #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
                        #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")

        log_string += ep_string
        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1) * (
                               locs['num_learning_iterations'] - locs['it']):.1f}s\n""")

        print(log_string)
        
        