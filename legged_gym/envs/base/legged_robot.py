

from legged_gym import LEGGED_GYM_ROOT_DIR, envs
from time import time
from warnings import WarningMessage
import numpy as np
import os

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
from torch import Tensor
from typing import Tuple, Dict

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.terrain import Terrain, TerrainType
from legged_gym.utils.terrain_unity import TerrainUnity
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float
from legged_gym.utils.helpers import class_to_dict
from .legged_robot_config import LeggedRobotCfg
from legged_gym.scripts import plot_rew
import queue
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
import threading
import queue
import random
import time
import math

COM_OFFSET = torch.tensor([0.012731, 0.002186, 0.000515])  #used to compute foot_pos
HIP_OFFSETS = torch.tensor([
    [0.1881, 0.04675, 0.],
    [0.1881, -0.04675, 0.],
    [-0.1881, 0.04675, 0.],
    [-0.1881, -0.04675, 0.]]) + COM_OFFSET

class LeggedRobot(BaseTask):
    def __init__(self, cfg: LeggedRobotCfg, sim_params, physics_engine, sim_device, headless):
        """ Parses the provided config file,
            calls create_sim() (which creates, simulation, terrain and environments),
            initilizes pytorch buffers used during training

        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.init_done = False
        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        self._prepare_reward_function()
        if self.cfg.terrain.plot_flag :
            self.rew_dict = {key: 0 for key in self.reward_names}
            self.data_queue = queue.Queue()
            self.data_queue.put(self.rew_dict)
            plotter_thread = threading.Thread(target=plot_rew.run_sender, args=(self.data_queue,))
            plotter_thread.start()

        self.init_done = True
        self.step_out_flat_counter = 0
        self.step_out_flat_flag = False    # always False
        self.set_flat_env_origin = True    # always True

    def reset(self):
        """ Reset all robots"""
        self.reset_idx(torch.arange(self.num_envs, device=self.device))

        if self.cfg.env.actor_obs_hist_steps is not None:
            self.obs_buf_history.reset(
                torch.arange(self.num_envs, device=self.device),
                self.obs_buf[torch.arange(self.num_envs, device=self.device)])
        obs, privileged_obs, terrain_obs, _, _, _, _ = self.step(torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False))
        return obs, privileged_obs, terrain_obs

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        # step physics and render each frame
        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
            if self.cfg.domain_rand.add_dof_lag:
                q = self.dof_pos
                dq = self.dof_vel
                self.dof_lag_buffer[:,:,1:] = self.dof_lag_buffer[:,:,:self.cfg.domain_rand.dof_lag_timesteps_range[1]].clone()
                self.dof_lag_buffer[:,:,0] = torch.cat((q, dq), 1).clone()
            if self.cfg.domain_rand.add_dof_pos_vel_lag:
                q = self.dof_pos
                self.dof_pos_lag_buffer[:,:,1:] = self.dof_pos_lag_buffer[:,:,:self.cfg.domain_rand.dof_pos_lag_timesteps_range[1]].clone()
                self.dof_pos_lag_buffer[:,:,0] = q.clone()
                dq = self.dof_vel
                self.dof_vel_lag_buffer[:,:,1:] = self.dof_vel_lag_buffer[:,:,:self.cfg.domain_rand.dof_vel_lag_timesteps_range[1]].clone()
                self.dof_vel_lag_buffer[:,:,0] = dq.clone()
            if self.cfg.domain_rand.add_imu_lag:
                self.gym.refresh_actor_root_state_tensor(self.sim)
                self.base_quat[:] = self.root_states[:, 3:7]
                self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
                self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
                self.imu_lag_buffer[:,:,1:] = self.imu_lag_buffer[:,:,:self.cfg.domain_rand.imu_lag_timesteps_range[1]].clone()
                self.imu_lag_buffer[:,:,0] = torch.cat((self.base_ang_vel, self.projected_gravity), 1).clone()
        reset_env_ids = self.post_physics_step()

        # return clipped obs, clipped states (None), rewards, dones and infos
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.cfg.env.actor_obs_hist_steps is not None:
            self.obs_buf_history.reset(reset_env_ids, self.obs_buf[reset_env_ids])
            self.obs_buf_history.insert(self.obs_buf)
            policy_obs = self.obs_buf_history.get_obs_vec(np.arange(self.actor_obs_hist_steps))
        else:
            policy_obs = self.obs_buf
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        
        return policy_obs, self.privileged_obs_buf, self.terrain_obs_buf, self.rew_buf*self.dt, self.reset_buf, self.extras, reset_env_ids

    def get_observations(self):
        if self.cfg.env.actor_obs_hist_steps is not None:
            policy_obs = self.obs_buf_history.get_obs_vec(np.arange(self.actor_obs_hist_steps))
        else:
            policy_obs = self.obs_buf
        return policy_obs
    
    def get_dones(self):
        return self.reset_buf
    
    def get_terrain_observations(self):
        terrain_obs = self.terrain_obs_buf
        return terrain_obs

    def post_physics_step(self):
        """ check terminations, compute observations and rewards
            calls self._post_physics_step_callback() for common computations 
            calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.base_euler_xyz = self.quaternion_to_euler(self.base_quat)
        
        self._post_physics_step_callback()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        self.compute_observations() # in some cases a simulation step might be required to refresh some obs (for example body positions)
        
        self.last_last_actions[:] = torch.clone(self.last_actions[:])
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_base_lin_vel[:] = self.base_lin_vel[:]
        self.last_base_ang_vel[:] = self.base_ang_vel[:]

        if self.viewer and self.enable_viewer_sync and self.cfg.terrain.debug_viz:
            self._draw_debug_vis()

        return env_ids
    
    def quaternion_to_euler(self, q):
        """
        Convert a quaternion into euler angles (yaw, pitch, roll)
        Quaternion format: [x, y, z, w]
        """
        # Extract the values from the quaternion
        norm = torch.norm(q,dim = 1)
        norm = torch.where(norm == 0, 1e-8, norm)
        q = q / norm.unsqueeze(-1)
        x, y, z, w = q[:,0], q[:,1], q[:,2], q[:,3]

        # Calculate yaw (psi), pitch (theta), and roll (phi)
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = torch.atan2(t0, t1).unsqueeze(-1)
        
        t2 = +2.0 * (w * y - z * x)
        t2 = torch.clip(t2, -1.0 ,1.0)
        pitch_y = torch.asin(t2).unsqueeze(-1)
        
        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = torch.atan2(t3, t4).unsqueeze(-1)

        eular = torch.cat((roll_x,pitch_y,yaw_z),dim=-1)
        
        return eular

    def check_termination(self):
        """ Check if environments need to be reset
        """
        self.reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        contact_force_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1., dim=1)
        # trapped_buffer = self.still_buffer > 20

        base_ang_pitch_buf = torch.abs(self.base_euler_xyz[:,1]) > 85 / 180  * torch.pi
        base_ang__roll_buf = torch.abs(self.base_euler_xyz[:,0]) > 80 / 180  * torch.pi
        self.time_out_buf = self.episode_length_buf > self.max_episode_length # no terminal reward for time-outs
        base_height = self.root_states[:, 2] - torch.mean(self.terrain_heights_around_root,dim=1)
        # base_height = self.root_states[:, 2]
        base_height_buf = base_height < 0.15
        
        self.reset_buf |= contact_force_buf
        self.reset_buf |= base_height_buf
        self.reset_buf |= base_ang_pitch_buf
        self.reset_buf |= base_ang__roll_buf
        # self.reset_buf |= trapped_buffer
        
        if self.cfg.rewards.using_heading_track_termination:
            tracking_heading_time = self.cfg.rewards.tracking_heading_time
            tracking_heading_time_out = self.episode_length_buf*self.dt > tracking_heading_time
            filed_tracking_heading = torch.zeros_like(tracking_heading_time_out,dtype=torch.bool)
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[self.noflat_idx, 1], forward[self.noflat_idx, 0])
            error = wrap_to_pi(self.commands[self.noflat_idx, 3] - heading)
            filed_tracking_heading[self.noflat_idx] = error.abs() > torch.pi / 6
            filed_tracking_heading &= tracking_heading_time_out
            self.reset_buf |= filed_tracking_heading
        
        self.reset_buf |= self.time_out_buf


    def reset_idx(self, env_ids):
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return
        # update curriculum, 适用WJZ论文
        if self.cfg.terrain.curriculum:
            if not self.step_out_flat_flag:
                self._update_terrain_curriculum_wjz(env_ids)
            else:
                if self.set_flat_env_origin:
                    self.terrain_levels[self.rough_flat_idx] = torch.randint(0, self.cfg.terrain.num_rows, (self.rough_flat_idx.shape[0],), device=self.device)
                    self.env_origins[self.rough_flat_idx] = self.terrain_origins[self.terrain_levels[self.rough_flat_idx], self.terrain_types[self.rough_flat_idx]]
                    self.set_flat_env_origin = False    
                mask_rough_flat = torch.isin(env_ids,self.rough_flat_idx)
                rough_flat_env_ids = env_ids[mask_rough_flat]
                if self.cfg.commands.curriculum:
                    if self.cfg.commands.using_new_curr:
                        self.update_command_curriculum_onroughflat_counter(rough_flat_env_ids)
                    else:
                        if (self.common_step_counter % self.max_episode_length==0):
                            self.update_command_curriculum_onroughflat(rough_flat_env_ids)
                mask_noflat = ~torch.isin(env_ids,self.rough_flat_idx)
                noflat_env_ids = env_ids[mask_noflat]
                self._update_terrain_curriculum_wjz(noflat_env_ids)
        
        # 更新速度指令,适用于平面地形和非wjz版本
        if self.cfg.terrain.mesh_type == 'plane':    
            if self.cfg.commands.curriculum:
                if self.cfg.commands.using_new_curr:
                    self.update_command_curriculum_counter(env_ids)
                else:
                    if (self.common_step_counter % self.max_episode_length==0):
                        self.update_command_curriculum(env_ids)
        
        # reset robot states,wjz版本用                
        if not self.step_out_flat_flag:
            self._reset_dofs(env_ids)
            self._reset_root_states(env_ids)
        else:
            self._reset_dofs(env_ids)
            
            mask_rough_flat = torch.isin(env_ids,self.rough_flat_idx)
            rough_flat_env_ids = env_ids[mask_rough_flat]
            self._reset_root_states_roughflat(rough_flat_env_ids)
            
            mask_noflat = ~torch.isin(env_ids,self.rough_flat_idx)
            noflat_env_ids = env_ids[mask_noflat]
            self._reset_root_states(noflat_env_ids)
            
        # reset robot states,平面地形和其他情况用
        if self.cfg.terrain.mesh_type == 'plane':
            self._reset_dofs(env_ids)
            self._reset_root_states(env_ids)

        # reset command
        if self.step_out_flat_flag:
            mask_rough_flat = torch.isin(env_ids,self.rough_flat_idx)
            rough_flat_env_ids = env_ids[mask_rough_flat]
            self._resample_commands_onroughflat(rough_flat_env_ids)
            self.reinforce_low_command(rough_flat_env_ids)
            
            mask_noflat = ~torch.isin(env_ids,self.rough_flat_idx)
            noflat_env_ids = env_ids[mask_noflat]
            self._resample_commands(noflat_env_ids)
        else:
            self._resample_commands(env_ids)

        # Randomize joint parameters:
        self.randomize_dof_props(env_ids)
        self._refresh_actor_dof_props(env_ids)
        self.randomize_lag_props(env_ids)
        
        # reset buffers
        self.last_last_actions[env_ids] = 0.
        self.last_actions[env_ids] = 0.
        self.actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.still_buffer[env_ids] = 0
        self.base_quat[env_ids] = self.root_states[env_ids, 3:7]
        self.base_lin_vel[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.root_states[env_ids, 7:10])
        self.base_ang_vel[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.root_states[env_ids, 10:13])
        self.projected_gravity[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.gravity_vec[env_ids])
        self.base_euler_xyz[env_ids] = self.quaternion_to_euler(self.base_quat[env_ids])
                # update height measurements
        if self.cfg.terrain.measure_heights:
            self.terrain_heights_around_root = self._get_terrain_heights_around_root()
            self.terrain_heights_around_feet = self._get_terrain_heights_around_feet()
        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            # self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length
            self.episode_sums[key][env_ids] = 0.
        # log additional curriculum info
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        if self.cfg.commands.curriculum and (self.cfg.terrain.mesh_type == 'plane'):
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
            self.extras["episode"]["max_command_y"] = self.command_ranges["lin_vel_y"][1]
            self.extras["episode"]["max_command_yaw"] = self.command_ranges["ang_vel_yaw"][1]
        if self.rough_flat_idx != None:
            self.extras["episode"]["max_command_x_flat"] = self.command_ranges_onroughflat["lin_vel_x"][1]
            self.extras["episode"]["max_command_y_flat"] = self.command_ranges_onroughflat["lin_vel_y"][1]
            self.extras["episode"]["max_command_yaw_flat"] = self.command_ranges_onroughflat["ang_vel_yaw"][1]

        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
            
    def randomize_lag_props(self,env_ids): 
        if self.cfg.domain_rand.add_lag:   
            self.lag_buffer[env_ids, :, :] = 0.0
            if self.cfg.domain_rand.randomize_lag_timesteps:
                self.lag_timestep[env_ids] = torch.randint(self.cfg.domain_rand.lag_timesteps_range[0],self.cfg.domain_rand.lag_timesteps_range[1]+1,(len(env_ids),),device=self.device) 
            else:
                self.lag_timestep[env_ids] = self.cfg.domain_rand.lag_timesteps_range[1]
        if self.cfg.domain_rand.add_dof_lag:
            self.dof_lag_buffer[env_ids, :, :] = 0.0
            if self.cfg.domain_rand.randomize_dof_lag_timesteps:
                self.dof_lag_timestep[env_ids] = torch.randint(self.cfg.domain_rand.dof_lag_timesteps_range[0],
                                                        self.cfg.domain_rand.dof_lag_timesteps_range[1]+1, (len(env_ids),),device=self.device)
            else:
                self.dof_lag_timestep[env_ids] = self.cfg.domain_rand.dof_lag_timesteps_range[1]
 
        if self.cfg.domain_rand.add_imu_lag:                
            self.imu_lag_buffer[env_ids, :, :] = 0.0   
            if self.cfg.domain_rand.randomize_imu_lag_timesteps:
                self.imu_lag_timestep[env_ids] = torch.randint(self.cfg.domain_rand.imu_lag_timesteps_range[0],
                                                        self.cfg.domain_rand.imu_lag_timesteps_range[1]+1, (len(env_ids),),device=self.device)
            else:
                self.imu_lag_timestep[env_ids] = self.cfg.domain_rand.imu_lag_timesteps_range[1]
    
        if self.cfg.domain_rand.add_dof_pos_vel_lag:
            self.dof_pos_lag_buffer[env_ids, :, :] = 0.0
            self.dof_vel_lag_buffer[env_ids, :, :] = 0.0
            if self.cfg.domain_rand.randomize_dof_pos_lag_timesteps:
                self.dof_pos_lag_timestep[env_ids] = torch.randint(self.cfg.domain_rand.dof_pos_lag_timesteps_range[0],
                                                        self.cfg.domain_rand.dof_pos_lag_timesteps_range[1]+1, (len(env_ids),),device=self.device)
            else:
                self.dof_pos_lag_timestep[env_ids] = self.cfg.domain_rand.dof_pos_lag_timesteps_range[1]
            if self.cfg.domain_rand.randomize_dof_vel_lag_timesteps:
                self.dof_vel_lag_timestep[env_ids] = torch.randint(self.cfg.domain_rand.dof_vel_lag_timesteps_range[0],
                                                        self.cfg.domain_rand.dof_vel_lag_timesteps_range[1]+1, (len(env_ids),),device=self.device)
            else:
                self.dof_vel_lag_timestep[env_ids] = self.cfg.domain_rand.dof_vel_lag_timesteps_range[1]
            
    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
            if self.cfg.terrain.plot_flag:
                if name in self.rew_dict:
                    # 只对存在的键进行操作
                    self.rew_dict[name] = rew.item()
                self.data_queue.put(self.rew_dict)
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
    
    def compute_observations(self):
        """ Computes observations"""
        if self.cfg.domain_rand.add_dof_lag:
            self.lagged_dof_pos = self.dof_lag_buffer[torch.arange(self.num_envs), :self.num_actions, self.dof_lag_timestep.int()]
            self.lagged_dof_vel = self.dof_lag_buffer[torch.arange(self.num_envs), -self.num_actions:, self.dof_lag_timestep.int()]        
        elif self.cfg.domain_rand.add_dof_pos_vel_lag:
            self.lagged_dof_pos = self.dof_pos_lag_buffer[torch.arange(self.num_envs), :, self.dof_pos_lag_timestep.int()]
            self.lagged_dof_vel = self.dof_vel_lag_buffer[torch.arange(self.num_envs), :, self.dof_vel_lag_timestep.int()]
        else:
            self.lagged_dof_pos = self.dof_pos
            self.lagged_dof_vel = self.dof_vel
        
        if self.cfg.domain_rand.add_imu_lag:    
            self.lagged_imu = self.imu_lag_buffer[torch.arange(self.num_envs), :, self.imu_lag_timestep.int()]
            self.lagged_base_ang_vel = self.lagged_imu[:,:3].clone()
            self.lagged_projected_gravity = self.lagged_imu[:,-3:].clone()
        else:              
            self.lagged_base_ang_vel = self.base_ang_vel[:,:3]
            self.lagged_projected_gravity = self.projected_gravity[:,-3:]
            
        self.obs_buf = torch.cat((  torch.sin(2 * torch.pi * self.phase).unsqueeze(1),                                      # 1
                                    torch.cos(2 * torch.pi * self.phase).unsqueeze(1),                                      # 1
                                    self.commands[:, :3] * self.commands_scale,                                             # 3
                                    (self.lagged_dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,                 # 12
                                    self.lagged_dof_vel * self.obs_scales.dof_vel,                                          # 12
                                    self.actions,                                                                           # 12
                                    self.lagged_base_ang_vel * self.obs_scales.ang_vel,                                     # 3
                                    self.lagged_projected_gravity                                                           # 3
                                    ),dim=-1)                 
        
        contact_forces_scale, contact_forces_shift = self.get_scale_shift(self.cfg.normalization.contact_force_range)
        privileged_obs_buf = torch.cat((self.obs_buf,
                                        self.base_lin_vel * self.obs_scales.lin_vel,                                                    # 3
                                        (self.contact_forces.view(self.num_envs, -1) - contact_forces_shift) * contact_forces_scale,    # 51   
                                        self.rand_push_force[:, :2],                                                                    # 2
                                        self.rand_push_torque,                                                                          # 3
                                        self.friction,                                                                                  # 1
                                        self.restitution,                                                                               # 1
                                        self.com * self.obs_scales.mass,                                                                # 4
                                        (self.cdes < 0.2).float() ,                                                                     # 4
                                        ), dim=-1)

        heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.terrain_heights_around_root, -1, 1.) * self.obs_scales.height_measurements
        self.privileged_history.appendleft(privileged_obs_buf)
        self.privileged_obs_buf = torch.cat([self.privileged_history[i] for i in range(self.cfg.env.critic_obs_hist_steps)], dim=1)
        self.height_history.appendleft(heights)
        self.terrain_obs_buf = torch.cat([self.height_history[i] for i in range(self.cfg.env.critic_obs_hist_steps)], dim=1)

        # add noise if needed
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec[:45]

    def create_sim(self):
        """ Creates simulation, terrain and evironments
        """
        self.up_axis_idx = 2 # 2 for z, 1 for y -> adapt gravity accordingly
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
        if mesh_type=='plane':
            self._create_ground_plane()
        elif mesh_type=='heightfield':
            self._create_heightfield()
        elif mesh_type=='trimesh':
            self._create_trimesh()
        elif mesh_type=='unity':
            self._create_terrain_unity()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh, unity]")
        self._create_envs()

    def set_camera(self, position, lookat):
        """ Set camera position and direction
        """
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    #------------- Callbacks --------------
    def randomize_rigid_body_props(self, env_ids):
        ''' Randomise some of the rigid body properties of the actor in the given environments, i.e.
            sample the mass, centre of mass position, friction and restitution.'''
        # From Walk These Ways:
        if self.cfg.domain_rand.randomize_base_mass:
            min_payload, max_payload = self.cfg.domain_rand.added_mass_range
            step = 5.0
            min_discrete = torch.floor(torch.tensor(min_payload / step, device=self.device)) * step
            max_discrete = torch.ceil(torch.tensor(max_payload / step, device=self.device)) * step
            num_steps = int((max_discrete - min_discrete) / step) + 1
            discrete_values = torch.arange(num_steps, device=self.device, dtype=torch.float) * step + min_discrete
            indices = torch.randint(0, num_steps, (len(env_ids), 1), device=self.device)
            self.payload_masses[env_ids] = discrete_values[indices]
        
        if self.cfg.domain_rand.randomize_link_mass:
            min_link_mass, max_link_mass = self.cfg.domain_rand.added_link_mass_range

            self.link_masses[env_ids] = torch_rand_float(min_link_mass, max_link_mass, (len(env_ids), self.num_bodies-1), device=self.device)

        if self.cfg.domain_rand.randomize_com:
            comx_displacement, comy_displacement, comz_displacement = self.cfg.domain_rand.com_displacement_range
            self.com_displacements[env_ids, :] = torch.cat((torch_rand_float(comx_displacement[0], comx_displacement[1], (len(env_ids), 1), device=self.device),
                                                            torch_rand_float(comy_displacement[0], comy_displacement[1], (len(env_ids), 1), device=self.device),
                                                            torch_rand_float(comz_displacement[0], comz_displacement[1], (len(env_ids), 1), device=self.device)),
                                                            dim=-1)
            
        if self.cfg.domain_rand.randomize_link_com:
            comx_displacement, comy_displacement, comz_displacement = self.cfg.domain_rand.link_com_displacement_range
            self.link_com_displacements[env_ids, :, :] = torch.cat((torch_rand_float(comx_displacement[0], comx_displacement[1], (len(env_ids), self.num_bodies-1), device=self.device).unsqueeze(2),
                                                                    torch_rand_float(comy_displacement[0], comy_displacement[1], (len(env_ids), self.num_bodies-1), device=self.device).unsqueeze(2),
                                                                    torch_rand_float(comz_displacement[0], comz_displacement[1], (len(env_ids), self.num_bodies-1), device=self.device).unsqueeze(2)),
                                                                    dim=-1)

        if self.cfg.domain_rand.randomize_friction:
            min_friction, max_friction = self.cfg.domain_rand.friction_range
            self.friction[env_ids, :] = torch_rand_float(min_friction, max_friction, (len(env_ids), 1), device=self.device)

        if self.cfg.domain_rand.randomize_restitution:
            min_restitution, max_restitution = self.cfg.domain_rand.restitution_range
            self.restitution[env_ids] = torch_rand_float(min_restitution, max_restitution, (len(env_ids), 1), device=self.device)
        
        if self.cfg.domain_rand.randomize_base_inertia:
            inertia_x, inertia_y, inertia_z = self.cfg.domain_rand.base_inertial_range
            self.base_inertia_x[env_ids, :, :] = torch_rand_float(inertia_x[0], inertia_x[1], (len(env_ids), 1), device=self.device)
            self.base_inertia_y[env_ids, :, :] = torch_rand_float(inertia_y[0], inertia_y[1], (len(env_ids), 1), device=self.device)
            self.base_inertia_z[env_ids, :, :] = torch_rand_float(inertia_z[0], inertia_z[1], (len(env_ids), 1), device=self.device)
            
        if self.cfg.domain_rand.randomize_link_inertia:
            inertia_x, inertia_y, inertia_z = self.cfg.domain_rand.link_inertial_range
            self.link_inertia_x[env_ids, :, :] = torch_rand_float(inertia_x[0], inertia_x[1], (len(env_ids), self.num_bodies-1), device=self.device)
            self.link_inertia_y[env_ids, :, :] = torch_rand_float(inertia_y[0], inertia_y[1], (len(env_ids), self.num_bodies-1), device=self.device)
            self.link_inertia_z[env_ids, :, :] = torch_rand_float(inertia_z[0], inertia_z[1], (len(env_ids), self.num_bodies-1), device=self.device)
    
    def randomize_dof_props(self, env_ids):

        # Randomise the motor strength:
        if self.cfg.domain_rand.randomize_torque:
            motor_strength_ranges = self.cfg.domain_rand.torque_multiplier_range
            self.torque_multi[env_ids] = torch_rand_float(motor_strength_ranges[0], motor_strength_ranges[1], (len(env_ids),self.num_actions), device=self.device)

        if self.cfg.domain_rand.randomize_motor_offset:
            min_offset, max_offset = self.cfg.domain_rand.motor_offset_range
            self.motor_offsets[env_ids, :] = torch_rand_float(min_offset, max_offset, (len(env_ids),self.num_actions), device=self.device)
        
        if self.cfg.domain_rand.randomize_pd_gains:
            p_gains_range = self.cfg.domain_rand.stiffness_multiplier_range
            d_gains_range = self.cfg.domain_rand.damping_multiplier_range

            self.randomized_p_gains[env_ids] = torch_rand_float(p_gains_range[0], p_gains_range[1], (len(env_ids),self.num_actions), device=self.device) * self.p_gains
            self.randomized_d_gains[env_ids] =  torch_rand_float(d_gains_range[0], d_gains_range[1], (len(env_ids),self.num_actions), device=self.device) * self.d_gains    
             
        if self.cfg.domain_rand.randomize_joint_friction:
            joint_friction_range = self.cfg.domain_rand.joint_friction_range
            self.joint_friction_coeffs[env_ids] = torch_rand_float(joint_friction_range[0], joint_friction_range[1], (len(env_ids), self.num_actions), device=self.device)

        if self.cfg.domain_rand.randomize_joint_damping:
            joint_damping_range = self.cfg.domain_rand.joint_damping_range
            self.joint_damping_coeffs[env_ids] = torch_rand_float(joint_damping_range[0], joint_damping_range[1], (len(env_ids), self.num_actions), device=self.device)

        if self.cfg.domain_rand.randomize_joint_armature:
            joint_armature_range = self.cfg.domain_rand.joint_armature_range
            self.joint_armatures[env_ids] = torch_rand_float(joint_armature_range[0], joint_armature_range[1], (len(env_ids), self.num_actions), device=self.device)
            
    def _process_rigid_shape_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
        """
        if self.cfg.domain_rand.randomize_friction:
            for s in range(len(props)):
                props[s].friction = self.friction[env_id]
        if self.cfg.domain_rand.randomize_restitution:
            for s in range(len(props)):
                props[s].restitution = self.restitution[env_id]
        return props

    def _process_dof_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the lr_p1

        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id

        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id==0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item() * self.cfg.rewards.soft_torque_limit
                # soft limits
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        return props

    def _process_rigid_body_props(self, props, env_id):
        if self.cfg.domain_rand.randomize_base_mass:
            props[0].mass = self.default_rigid_body_mass[0] + self.payload_masses[env_id]
        
        if self.cfg.domain_rand.randomize_link_mass:
            for i in range(1, len(props)):
                props[i].mass = self.default_rigid_body_mass[i] * self.link_masses[env_id, i-1]
        
        if self.cfg.domain_rand.randomize_com:
             props[0].com = gymapi.Vec3(self.default_rigid_body_com[0,0],
                                        self.default_rigid_body_com[0,1],
                                        self.default_rigid_body_com[0,2],) + \
                            gymapi.Vec3(self.com_displacements[env_id, 0], 
                                        self.com_displacements[env_id, 1],
                                        self.com_displacements[env_id, 2])
             
        if self.cfg.domain_rand.randomize_link_com:
            for i in range(1, len(props)):
                props[i].com = gymapi.Vec3(self.default_rigid_body_com[i,0],
                                           self.default_rigid_body_com[i,1],
                                           self.default_rigid_body_com[i,2],) + \
                               gymapi.Vec3(self.link_com_displacements[env_id, i-1, 0], 
                                           self.link_com_displacements[env_id, i-1, 1],
                                           self.link_com_displacements[env_id, i-1, 2])   
                
        if self.cfg.domain_rand.randomize_base_inertia:
            props[0].inertia.x.x = self.default_rigid_body_diag_inertia[0,0] * self.base_inertia_x[env_id]
            props[0].inertia.y.y = self.default_rigid_body_diag_inertia[0,0] * self.base_inertia_y[env_id]
            props[0].inertia.z.z = self.default_rigid_body_diag_inertia[0,0] * self.base_inertia_z[env_id]
                
        if self.cfg.domain_rand.randomize_link_inertia:
            for i in range(1, len(props)):
                props[i].inertia.x.x = self.default_rigid_body_diag_inertia[i,0] * self.link_inertia_x[env_id, i-1]
                props[i].inertia.y.y = self.default_rigid_body_diag_inertia[i,0] * self.link_inertia_y[env_id, i-1]
                props[i].inertia.z.z = self.default_rigid_body_diag_inertia[i,0] * self.link_inertia_z[env_id, i-1]  
             
        self.com[env_id,0] = props[0].com.x
        self.com[env_id,1] = props[0].com.y
        self.com[env_id,2] = props[0].com.z
        self.com[env_id,3] = props[0].mass
        for i in range(len(props)):
            self.total_mass[env_id] += props[i].mass
         
        return props
    
    def _refresh_actor_dof_props(self, env_ids):

        for env_id in env_ids:
            dof_props = self.gym.get_actor_dof_properties(self.envs[env_id], 0)

            for i in range(self.num_dof):
                if self.cfg.domain_rand.randomize_joint_friction:
                    dof_props["friction"][i] = self.joint_friction_coeffs[env_id, i]
                if self.cfg.domain_rand.randomize_joint_damping:
                    dof_props["damping"][i] = self.joint_damping_coeffs[env_id, i]
                if self.cfg.domain_rand.randomize_joint_armature:
                    dof_props["armature"][i] = self.joint_armatures[env_id, i]

            self.gym.set_actor_dof_properties(self.envs[env_id], 0, dof_props)

    def _refresh_actor_rigid_shape_props(self, env_ids):
        ''' Refresh the rigid shape properties of the actor in the given environments, i.e.
            set the friction and restitution coefficients to the desired values.
        '''
        # From Walk These Ways:
        for env_id in env_ids:
            rigid_shape_props = self.gym.get_actor_rigid_shape_properties(self.envs[env_id], 0)

            for i in range(len(rigid_shape_props)):
                rigid_shape_props[i].friction = self.friction[env_id, 0]
                rigid_shape_props[i].restitution = self.restitution[env_id, 0]

            self.gym.set_actor_rigid_shape_properties(self.envs[env_id], 0, rigid_shape_props)
    
    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
            在计算终止条件、奖励和观测值之前调用的回调函数
            默认行为：根据目标和航向计算角度速度指令，计算测量的地形高度并随机推动机器人。  
        """                    
        if self.cfg.domain_rand.push_robots:
            i = int(self.common_step_counter/self.cfg.domain_rand.update_step)
            if i >= len(self.cfg.domain_rand.push_duration):
                i = len(self.cfg.domain_rand.push_duration) - 1
            duration = self.cfg.domain_rand.push_duration[i]/self.dt
            if self.common_step_counter % self.cfg.domain_rand.push_interval <= duration:
                self._push_robots() 
            else:
                self.rand_push_force.zero_()
                self.rand_push_torque.zero_()

    def _resample_commands(self, env_ids):
        """ Randommly select commands of some environments

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        if len(env_ids) == 0:
            return
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids), 1), device=self.device).squeeze(1)

        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)

        
    def _resample_commands_onroughflat(self, env_ids):
        """ Randommly select commands of some environments

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        if len(env_ids) == 0:
            return
        
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges_onroughflat["lin_vel_x"][0], self.command_ranges_onroughflat["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges_onroughflat["lin_vel_y"][0], self.command_ranges_onroughflat["lin_vel_y"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 2] = torch_rand_float(self.command_ranges_onroughflat["ang_vel_yaw"][0], self.command_ranges_onroughflat["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)
    
    
    def reinforce_low_command(self,env_ids):
        if len(env_ids) == 0:
            return
        reset_to_low_cmd = torch.rand(len(env_ids),device=self.device) < 0.2
        num_env = reset_to_low_cmd.sum().item()
        if num_env == 0:
            return
        self.commands[env_ids[reset_to_low_cmd], 0] = torch_rand_float(-0.4,0.4, (num_env, 1), device=self.device).squeeze(1)
        self.commands[env_ids[reset_to_low_cmd], 1] = torch_rand_float(-0.4,0.4, (num_env, 1), device=self.device).squeeze(1)
        self.commands[env_ids[reset_to_low_cmd], 2] = torch_rand_float(-0.4,0.4, (num_env, 1), device=self.device).squeeze(1)

    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        #pd controller
        # actions_scaled = actions * self.cfg.control.action_scale
        actions_scaled = actions * torch.tensor(self.cfg.control.action_scale,device=self.device).repeat(1,4)
        control_type = self.cfg.control.control_type

        if self.cfg.domain_rand.add_lag:
            self.lag_buffer[:,:,1:] = self.lag_buffer[:,:,:self.cfg.domain_rand.lag_timesteps_range[1]].clone()
            self.lag_buffer[:,:,0] = actions_scaled.clone()
            self.lagged_actions_scaled = self.lag_buffer[torch.arange(self.num_envs),:,self.lag_timestep.long()]
        else:
            self.lagged_actions_scaled = actions_scaled

        if self.cfg.domain_rand.randomize_pd_gains:
            p_gains = self.randomized_p_gains
            d_gains = self.randomized_d_gains
        else:
            p_gains = self.p_gains
            d_gains = self.d_gains

        if control_type=="P":
            torques = p_gains*(self.lagged_actions_scaled + self.default_dof_pos - self.dof_pos + self.motor_offsets) - d_gains*self.dof_vel 
        elif control_type=="V":
            torques = p_gains*(self.lagged_actions_scaled - self.dof_vel) - d_gains*(self.dof_vel - self.last_dof_vel)/self.sim_params.dt
        elif control_type=="T":
            torques = self.lagged_actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")

        if self.cfg.domain_rand.randomize_coulomb_friction:
            torques -= torch_rand_float(self.cfg.domain_rand.joint_viscous_range[0], self.cfg.domain_rand.joint_viscous_range[1], (self.num_envs, self.num_actions), device=self.device) * self.dof_vel -\
            torch_rand_float(self.cfg.domain_rand.joint_coulomb_range[0], self.cfg.domain_rand.joint_coulomb_range[1], (self.num_envs, self.num_actions), device=self.device)
         
        else: 
            torques = p_gains * \
                (self.lagged_actions_scaled + self.default_dof_pos -
                self.dof_pos + self.motor_offsets) - d_gains * self.dof_vel
                    
        if self.cfg.domain_rand.randomize_torque:
            motor_strength_ranges = self.cfg.domain_rand.torque_multiplier_range
            self.torque_multi = torch_rand_float(motor_strength_ranges[0], motor_strength_ranges[1], (self.num_envs,self.num_actions), device=self.device)
            torques *= self.torque_multi
            
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _reset_dofs(self, env_ids):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        # self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof), device=self.device)
        self.dof_pos[env_ids] = self.default_dof_pos 
        self.dof_vel[env_ids] = 0.

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _reset_root_states(self, env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base position
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            if self.cfg.init_state.randomize_start_xy:
                self.root_states[env_ids, :2] += torch_rand_float(-self.cfg.init_state.rand_xy_range, self.cfg.init_state.rand_xy_range, (len(env_ids), 2), device=self.device) # xy position within 1m of the center
            if self.cfg.init_state.randomize_start_z:
                self.root_states[env_ids, 2] += torch_rand_float(-self.cfg.init_state.rand_z_range, self.cfg.init_state.rand_z_range, (len(env_ids), 1), device=self.device) # xy position within 1m of the center
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device) # [7:10]: lin vel, [10:13]: ang vel
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _reset_root_states_roughflat(self, env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base position
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(-self.cfg.init_state.rand_xy_range, self.cfg.init_state.rand_xy_range, (len(env_ids), 2), device=self.device) # xy position within 1m of the center
            self.root_states[env_ids, 2:3] += torch_rand_float(-self.cfg.init_state.rand_z_range, self.cfg.init_state.rand_z_range, (len(env_ids), 1), device=self.device) # xy position within 1m of the center
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device) # [7:10]: lin vel, [10:13]: ang vel
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _push_robots(self):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity. 
        """
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        max_push_angular = self.cfg.domain_rand.max_push_ang_vel
        self.rand_push_force[:, :2] = torch_rand_float(
            -max_vel, max_vel, (self.num_envs, 2), device=self.device)  # lin vel x/y
        self.root_states[:, 7:9] = self.rand_push_force[:, :2]

        self.rand_push_torque = torch_rand_float(
            -max_push_angular, max_push_angular, (self.num_envs, 3), device=self.device)  #angular vel xyz

        self.root_states[:, 10:13] = self.rand_push_torque
        self.gym.set_actor_root_state_tensor(
            self.sim, gymtorch.unwrap_tensor(self.root_states))

    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
        # robots that walked far enough progress to harder terains
        # move_up = distance > self.terrain.env_length / 2
        move_up = distance > self.terrain.env_length * 0.3
        # robots that walked less than half of their required distance go to simpler terrains
        move_down = (distance < torch.norm(self.commands[env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        # Robots that solve the last level are sent to a random one
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids]>=self.max_terrain_level,
                                                   torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
                                                   torch.clip(self.terrain_levels[env_ids], 0)) # (the minumum level is zero)
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
    
    def _update_terrain_curriculum_wjz(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
        threshold = torch.norm(self.commands[env_ids, :2], dim=1)*self.max_episode_length_s
        
        move_up = distance > self.terrain.env_length * 0.3
        # robots that walked less than half of their required distance go to simpler terrains
        move_down = ( distance < 0.5 * threshold ) * ~move_up
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        
        # update command for robot step out roughest flat terrain  
        if not self.step_out_flat_flag:     
            max_level_idx = torch.where(self.terrain_levels == 10)[0]
            mask = torch.isin(max_level_idx, self.rough_flat_idx)
            flat_max_level_idx = max_level_idx[mask]
            self.step_out_flat_counter += flat_max_level_idx.shape[0]
            if self.step_out_flat_counter >= 2 * self.rough_flat_idx.shape[0]:
                self.step_out_flat_flag = True
                    
                    
        # Robots that solve the last level are sent to a random one
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids]>=self.max_terrain_level,
                                                   torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
                                                   torch.clip(self.terrain_levels[env_ids], 0)) # (the minumum level is zero)
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
                
    def update_command_curriculum_onroughflat(self, env_ids):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        if len(env_ids) == 0:
            return
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        lin_coe=self.cfg.commands.coe_curriculum_lin
        yaw_coe=self.cfg.commands.coe_curriculum_yaw
        
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > lin_coe * self.reward_scales["tracking_lin_vel"]:
            if torch.mean(self.episode_sums["tracking_ang_vel"][env_ids]) / self.max_episode_length > yaw_coe * self.reward_scales["tracking_ang_vel"]:
                self.command_ranges_onroughflat["lin_vel_x"][0] = np.clip(self.command_ranges_onroughflat["lin_vel_x"][0] - self.delta_vel_linx_onroughflat, -self.cfg.commands.max_curriculum_linx, 0.)
                self.command_ranges_onroughflat["lin_vel_x"][1] = np.clip(self.command_ranges_onroughflat["lin_vel_x"][1] + self.delta_vel_linx_onroughflat, 0., self.cfg.commands.max_curriculum_linx)
                
                self.command_ranges_onroughflat["lin_vel_y"][0] = np.clip(self.command_ranges_onroughflat["lin_vel_y"][0] - self.delta_vel_liny_onroughflat, -self.cfg.commands.max_curriculum_liny, 0.)
                self.command_ranges_onroughflat["lin_vel_y"][1] = np.clip(self.command_ranges_onroughflat["lin_vel_y"][1] + self.delta_vel_liny_onroughflat, 0., self.cfg.commands.max_curriculum_liny)
            
                self.command_ranges_onroughflat["ang_vel_yaw"][0]=np.clip(self.command_ranges_onroughflat["ang_vel_yaw"][0] - self.delta_vel_ang_onroughflat, -self.cfg.commands.max_curriculum_yaw, 0.)
                self.command_ranges_onroughflat["ang_vel_yaw"][1]=np.clip(self.command_ranges_onroughflat["ang_vel_yaw"][1] + self.delta_vel_ang_onroughflat, 0., self.cfg.commands.max_curriculum_yaw)
    
    def update_command_curriculum_onroughflat_counter(self, env_ids):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        if len(env_ids) == 0:
            return
        lin_coe=self.cfg.commands.coe_curriculum_lin
        yaw_coe=self.cfg.commands.coe_curriculum_yaw
        
        tracking_lin = self.episode_sums["tracking_lin_vel"][env_ids] / self.max_episode_length > lin_coe * self.reward_scales["tracking_lin_vel"]
        tracking_ang = self.episode_sums["tracking_ang_vel"][env_ids] / self.max_episode_length > yaw_coe * self.reward_scales["tracking_ang_vel"]
        tracking_command = tracking_lin * tracking_ang
        self.update_command_counter_onroughflat[env_ids] += tracking_command.int()
        filtered_elements =  self.update_command_counter_onroughflat[self.update_command_counter_onroughflat > self.cfg.commands.update_command_counter * self.counter_multi_roughflat]
        count = filtered_elements.size(0)
        if count >= self.cfg.commands.coe_envs_num * self.rough_flat_idx.shape[0]:
            self.command_ranges_onroughflat["lin_vel_x"][0] = np.clip(self.command_ranges_onroughflat["lin_vel_x"][0] - self.delta_vel_linx_onroughflat, -self.cfg.commands.max_curriculum_linx, 0.)
            self.command_ranges_onroughflat["lin_vel_x"][1] = np.clip(self.command_ranges_onroughflat["lin_vel_x"][1] + self.delta_vel_linx_onroughflat, 0., self.cfg.commands.max_curriculum_linx)
            
            self.command_ranges_onroughflat["lin_vel_y"][0] = np.clip(self.command_ranges_onroughflat["lin_vel_y"][0] - self.delta_vel_liny_onroughflat, -self.cfg.commands.max_curriculum_liny, 0.)
            self.command_ranges_onroughflat["lin_vel_y"][1] = np.clip(self.command_ranges_onroughflat["lin_vel_y"][1] + self.delta_vel_liny_onroughflat, 0., self.cfg.commands.max_curriculum_liny)
        
            self.command_ranges_onroughflat["ang_vel_yaw"][0]=np.clip(self.command_ranges_onroughflat["ang_vel_yaw"][0] - self.delta_vel_ang_onroughflat, -self.cfg.commands.max_curriculum_yaw, 0.)
            self.command_ranges_onroughflat["ang_vel_yaw"][1]=np.clip(self.command_ranges_onroughflat["ang_vel_yaw"][1] + self.delta_vel_ang_onroughflat, 0., self.cfg.commands.max_curriculum_yaw)
    

            self.update_command_counter_onroughflat.zero_()
            self.counter_multi_roughflat += 1
                    
    def update_command_curriculum(self, env_ids):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        lin_coe=self.cfg.commands.coe_curriculum_lin
        yaw_coe=self.cfg.commands.coe_curriculum_yaw
        
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > lin_coe * self.reward_scales["tracking_lin_vel"]:
            if torch.mean(self.episode_sums["tracking_ang_vel"][env_ids]) / self.max_episode_length > yaw_coe * self.reward_scales["tracking_ang_vel"]:
                self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - self.delta_vel_linx, -self.cfg.commands.max_curriculum_linx, 0.)
                self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + self.delta_vel_linx, 0., self.cfg.commands.max_curriculum_linx)
                
                self.command_ranges["lin_vel_y"][0] = np.clip(self.command_ranges["lin_vel_y"][0] - self.delta_vel_liny, -self.cfg.commands.max_curriculum_liny, 0.)
                self.command_ranges["lin_vel_y"][1] = np.clip(self.command_ranges["lin_vel_y"][1] + self.delta_vel_liny, 0., self.cfg.commands.max_curriculum_liny)
            
                self.command_ranges["ang_vel_yaw"][0]=np.clip(self.command_ranges["ang_vel_yaw"][0] - self.delta_vel_ang, -self.cfg.commands.max_curriculum_yaw, 0.)
                self.command_ranges["ang_vel_yaw"][1]=np.clip(self.command_ranges["ang_vel_yaw"][1] + self.delta_vel_ang, 0., self.cfg.commands.max_curriculum_yaw)
    
      
    def update_command_curriculum_counter(self, env_ids):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        lin_coe=self.cfg.commands.coe_curriculum_lin
        yaw_coe=self.cfg.commands.coe_curriculum_yaw                 
        tracking_lin = self.episode_sums["tracking_lin_vel"][env_ids] / self.max_episode_length > lin_coe * self.reward_scales["tracking_lin_vel"]
        tracking_ang = self.episode_sums["tracking_ang_vel"][env_ids] / self.max_episode_length > yaw_coe * self.reward_scales["tracking_ang_vel"]
        tracking_command = tracking_lin * tracking_ang
        self.update_command_counter[env_ids] += tracking_command.int()
        filtered_elements =  self.update_command_counter[self.update_command_counter > self.cfg.commands.update_command_counter * self.counter_multi]
        count = filtered_elements.size(0)
        if count > self.cfg.commands.coe_envs_num * self.num_envs:
            self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - self.delta_vel_linx, -self.cfg.commands.max_curriculum_linx, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + self.delta_vel_linx, 0., self.cfg.commands.max_curriculum_linx)
            
            self.command_ranges["lin_vel_y"][0] = np.clip(self.command_ranges["lin_vel_y"][0] - self.delta_vel_liny, -self.cfg.commands.max_curriculum_liny, 0.)
            self.command_ranges["lin_vel_y"][1] = np.clip(self.command_ranges["lin_vel_y"][1] + self.delta_vel_liny, 0., self.cfg.commands.max_curriculum_liny)
        
            self.command_ranges["ang_vel_yaw"][0]=np.clip(self.command_ranges["ang_vel_yaw"][0] - self.delta_vel_ang, -self.cfg.commands.max_curriculum_yaw, 0.)
            self.command_ranges["ang_vel_yaw"][1]=np.clip(self.command_ranges["ang_vel_yaw"][1] + self.delta_vel_ang, 0., self.cfg.commands.max_curriculum_yaw)

            self.update_command_counter.zero_()
            self.counter_multi += 1
            
    def _get_noise_scale_vec(self, cfg):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        noise_vec = torch.zeros(self.num_proprio_obs+self.num_privileged_obs+self.num_terrain_obs, device=self.device)
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales 
        noise_level = self.cfg.noise.noise_level
        noise_vec[:3] = noise_scales.gravity * noise_level
        noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[6:18] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[18:30] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[30:42] = 0. # previous actions
        noise_vec[42:45] = 0. # commands
        
        noise_vec[45:48] = noise_scales.lin_vel * noise_level * self.obs_scales.lin_vel
        noise_vec[48] = noise_scales.friction * noise_level
        noise_vec[49] = noise_scales.restitution * noise_level
        noise_vec[50:62] = noise_scales.contact_force * noise_level
        noise_vec[62:65] = noise_scales.com_pos * noise_level
        noise_vec[65] = noise_scales.com_mass * noise_level
        noise_vec[66:75] = 0.   # penished contact
                   
        if self.cfg.terrain.measure_heights:
            noise_vec[75:] = noise_scales.height_measurements* noise_level * self.obs_scales.height_measurements
        return noise_vec

    #----------------------------------------
    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        """
        # get gym GPU state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
        
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)

        # create some wrapper tensors for different slices
        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.rigid_body_state = gymtorch.wrap_tensor(rigid_body_state).view(self.num_envs, self.num_bodies, 13)
        
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]
        self.base_euler_xyz = self.quaternion_to_euler(self.base_quat)
        self.feet_vel = self.rigid_body_state[:,self.feet_indices, 7:13]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3) # shape: num_envs, num_bodies, xyz axis
        self.sensor_forces = gymtorch.wrap_tensor(sensor_tensor).view(self.num_envs, -1, 6)[..., :3] # shape: num_envs, num_feet, xyz axis

        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_last_dof_vel = torch.zeros(self.num_envs, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_last_feet_vel = torch.zeros(self.num_envs, self.num_feet, dtype=torch.float, device=self.device, requires_grad=False)
        self.lagged_actions_scaled = torch.zeros(self.num_envs, self.num_dof, dtype=torch.float,
                                            device=self.device,
                                            requires_grad=False)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.still_buffer = torch.zeros(self.num_envs, dtype=torch.int, device=self.device, requires_grad=False)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False) # x vel, y vel, yaw vel, heading
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False,) # TODO change this
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.last_base_lin_vel = torch.zeros_like(self.base_lin_vel)
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.last_base_ang_vel = torch.zeros_like(self.base_ang_vel)
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
            self.feet_height_points = self._init_feet_height_points()
            self.root_height_idx = self.num_height_points//2
            self.feet_height_idx = []
            for i in range(self.num_feet):
                self.feet_height_idx.append(self.num_feet_height_points//2 + i * self.num_feet_height_points)
        if self.cfg.terrain.measure_heights:
            self.terrain_heights_around_root = torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
            self.terrain_heights_around_feet = torch.zeros(self.num_envs, self.num_feet_height_points * self.num_feet, device=self.device, requires_grad=False)
        else:
            self.terrain_heights_around_root = 0
            self.terrain_heights_around_feet = 0
        self.last_feet_z = 0.02
        self.feet_height = torch.zeros((self.num_envs, 4), device=self.device)

        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            self.default_dof_pos[i] = angle
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)
        
        if self.cfg.commands.curriculum:
            self.delta_vel_linx = (self.cfg.commands.max_curriculum_linx - self.cfg.commands.ranges.lin_vel_x[1]) / self.cfg.commands.num_update_step
            self.delta_vel_liny = (self.cfg.commands.max_curriculum_liny - self.cfg.commands.ranges.lin_vel_y[1]) / self.cfg.commands.num_update_step
            self.delta_vel_ang = (self.cfg.commands.max_curriculum_yaw - self.cfg.commands.ranges.ang_vel_yaw[1]) / self.cfg.commands.num_update_step
            self.delta_vel_linx_onroughflat = (self.cfg.commands.max_curriculum_linx - self.cfg.commands.ranges_onroughflat.lin_vel_x[1]) / self.cfg.commands.num_update_step
            self.delta_vel_liny_onroughflat = (self.cfg.commands.max_curriculum_liny - self.cfg.commands.ranges_onroughflat.lin_vel_y[1]) / self.cfg.commands.num_update_step
            self.delta_vel_ang_onroughflat = (self.cfg.commands.max_curriculum_yaw - self.cfg.commands.ranges_onroughflat.ang_vel_yaw[1]) / self.cfg.commands.num_update_step
            if self.cfg.commands.using_new_curr:
                self.counter_multi = 1
                self.update_command_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
                self.counter_multi_roughflat = 1
                self.update_command_counter_onroughflat = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self.rand_push_force = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.rand_push_torque = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.ext_forces = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float)
        self.ext_torques = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float)
        self.is_first_add_force = True
        self.critic_obs_hist_steps = self.cfg.env.critic_obs_hist_steps
        self.privileged_history = deque(maxlen=self.critic_obs_hist_steps)
        self.height_history = deque(maxlen=self.critic_obs_hist_steps)
        for _ in range(self.cfg.env.critic_obs_hist_steps):
            self.privileged_history.append(torch.zeros(
                self.num_envs, self.cfg.env.single_num_privileged_obs, dtype=torch.float, device=self.device))
            self.height_history.append(torch.zeros(
                self.num_envs, self.cfg.env.single_num_terrain_obs, dtype=torch.float, device=self.device))
        self.init_lag_buffer()

    def init_lag_buffer(self):
        if self.cfg.domain_rand.add_lag:   
            self.lag_buffer = torch.zeros(self.num_envs,self.num_actions,self.cfg.domain_rand.lag_timesteps_range[1]+1,device=self.device)
            if self.cfg.domain_rand.randomize_lag_timesteps:
                self.lag_timestep = torch.randint(self.cfg.domain_rand.lag_timesteps_range[0],self.cfg.domain_rand.lag_timesteps_range[1]+1,(self.num_envs,),device=self.device) 
            else:
                self.lag_timestep = torch.ones(self.num_envs,device=self.device) * self.cfg.domain_rand.lag_timesteps_range[1]  
                 
        if self.cfg.domain_rand.add_dof_lag:
            self.dof_lag_buffer = torch.zeros(self.num_envs, 6, self.cfg.domain_rand.dof_lag_timesteps_range[1]+1,device=self.device)
            if self.cfg.domain_rand.randomize_dof_lag_timesteps:
                self.dof_lag_timestep = torch.randint(self.cfg.domain_rand.dof_lag_timesteps_range[0],
                                                        self.cfg.domain_rand.dof_lag_timesteps_range[1]+1, (self.num_envs,),device=self.device)
            else:
                self.dof_lag_timestep = torch.ones(self.num_envs,device=self.device) * self.cfg.domain_rand.dof_lag_timesteps_range[1]
        
        if self.cfg.domain_rand.add_imu_lag:
            self.imu_lag_buffer = torch.zeros(self.num_envs, 6, self.cfg.domain_rand.imu_lag_timesteps_range[1]+1,device=self.device)
            if self.cfg.domain_rand.randomize_imu_lag_timesteps:
                self.imu_lag_timestep = torch.randint(self.cfg.domain_rand.imu_lag_timesteps_range[0],
                                                        self.cfg.domain_rand.imu_lag_timesteps_range[1]+1, (self.num_envs,),device=self.device)
            else:
                self.imu_lag_timestep = torch.ones(self.num_envs,device=self.device) * self.cfg.domain_rand.imu_lag_timesteps_range[1]
                
        if self.cfg.domain_rand.add_dof_pos_vel_lag:
            self.dof_pos_lag_buffer = torch.zeros(self.num_envs,self.num_actions,self.cfg.domain_rand.dof_pos_lag_timesteps_range[1]+1,device=self.device)
            self.dof_vel_lag_buffer = torch.zeros(self.num_envs,self.num_actions,self.cfg.domain_rand.dof_vel_lag_timesteps_range[1]+1,device=self.device)
            if self.cfg.domain_rand.randomize_dof_pos_lag_timesteps:
                self.dof_pos_lag_timestep = torch.randint(self.cfg.domain_rand.dof_pos_lag_timesteps_range[0],
                                                        self.cfg.domain_rand.dof_pos_lag_timesteps_range[1]+1, (self.num_envs,),device=self.device)
            else:
                self.dof_pos_lag_timestep = torch.ones(self.num_envs,device=self.device) * self.cfg.domain_rand.dof_pos_lag_timesteps_range[1]
            if self.cfg.domain_rand.randomize_dof_vel_lag_timesteps:
                self.dof_vel_lag_timestep = torch.randint(self.cfg.domain_rand.dof_vel_lag_timesteps_range[0],
                                                        self.cfg.domain_rand.dof_vel_lag_timesteps_range[1]+1, (self.num_envs,),device=self.device)
            else:
                self.dof_vel_lag_timestep = torch.ones(self.num_envs,device=self.device) * self.cfg.domain_rand.dof_vel_lag_timesteps_range[1]

    def _prepare_reward_function(self):
        """ Prepares a list of reward functions, whcih will be called to compute the total reward.
            Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key) 
            # else:
            #     self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}

    def _create_ground_plane(self):
        """ Adds a ground plane to the simulation, sets friction and restitution based on the cfg.
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)
    
    def _create_heightfield(self):
        """ Adds a heightfield terrain to the simulation, sets parameters based on the cfg.
        """
        hf_params = gymapi.HeightFieldProperties()
        hf_params.column_scale = self.terrain.horizontal_scale
        hf_params.row_scale = self.terrain.horizontal_scale
        hf_params.vertical_scale = self.terrain.vertical_scale
        hf_params.nbRows = self.terrain.tot_cols
        hf_params.nbColumns = self.terrain.tot_rows 
        hf_params.transform.p.x = -self.terrain.border_size 
        hf_params.transform.p.y = -self.terrain.border_size
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution

        self.gym.add_heightfield(self.sim, self.terrain.heightsamples, hf_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_trimesh(self):
        """ Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
        # """
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]

        tm_params.transform.p.x = -self.terrain.cfg.border_size 
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), self.terrain.triangles.flatten(order='C'), tm_params)   
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)
    
    def _create_terrain_unity(self):
        """ Adds a terrain from Unity to the simulation, sets parameters based on the cfg.
        """
        self.terrain = TerrainUnity(gym=self.gym, sim=self.sim,device=self.device, num_envs=self.num_envs, cfg=self.cfg.terrain_unity)
        self.terrain.add_to_sim()
        
        # Generate height samples for compatibility
        # Create a simple height field from the terrain mesh
        terrain_mesh = self.terrain.terrain_mesh
        vertices = terrain_mesh.vertices
        
        # Debug: Print terrain mesh info
        print(f"Terrain mesh vertices shape: {vertices.shape}")
        print(f"Terrain mesh bounds: X[{vertices[:, 0].min():.3f}, {vertices[:, 0].max():.3f}], Y[{vertices[:, 1].min():.3f}, {vertices[:, 1].max():.3f}], Z[{vertices[:, 2].min():.3f}, {vertices[:, 2].max():.3f}]")
        
        # Get the bounds of the terrain
        min_x, min_y = vertices[:, 0].min(), vertices[:, 1].min()
        max_x, max_y = vertices[:, 0].max(), vertices[:, 1].max()
        
        # If terrain is flat in Y direction, use a reasonable range
        if abs(max_y - min_y) < 1e-6:  # Essentially flat in Y
            print("[WARNING] Terrain appears flat in Y direction, using default range")
            min_y, max_y = -50.0, 50.0  # Use a reasonable default range
        
        # Create a grid for height sampling
        grid_size = 100  # Adjust as needed
        x_coords = np.linspace(min_x, max_x, grid_size)
        y_coords = np.linspace(min_y, max_y, grid_size)
        
        # Sample heights from the mesh
        height_samples = np.zeros((grid_size, grid_size))
        for i, x in enumerate(x_coords):
            for j, y in enumerate(y_coords):
                # Cast a ray downward from (x, y, max_z) to find intersection
                ray_origins = np.array([[x, y, vertices[:, 2].max() + 1]])
                ray_directions = np.array([[0, 0, -1]])
                
                try:
                    ray_intersections, index_ray, index_tri = terrain_mesh.ray.intersects_location(
                        ray_origins=ray_origins,
                        ray_directions=ray_directions
                    )
                    if len(ray_intersections) > 0:
                        height_samples[i, j] = ray_intersections[0][2]
                except:
                    height_samples[i, j] = 0
        
        # Debug: Print height statistics
        print(f"Height samples range: {height_samples.min():.3f} to {height_samples.max():.3f}")
        print(f"Non-zero height samples: {np.count_nonzero(height_samples)} / {height_samples.size}")
        
        # Set terrain properties for compatibility
        self.terrain.heightsamples = height_samples.flatten().astype(np.float32)
        self.terrain.tot_rows = grid_size
        self.terrain.tot_cols = grid_size
        self.height_samples = torch.tensor(self.terrain.heightsamples, dtype=torch.float32).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)


    def _create_envs(self):
        """ Creates environments:
             1. loads the robot lr_p1/MJCF asset,
             2. For each environment
                2.1 creates the environment, 
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # save body names and dof names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        print("关节名字:",self.dof_names)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        self.num_feet = len(feet_names)
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])
            
        self.default_rigid_body_mass = torch.zeros(self.num_bodies, dtype=torch.float, device=self.device, requires_grad=False)
        self.default_rigid_body_com = torch.zeros((self.num_bodies,3), dtype=torch.float, device=self.device, requires_grad=False)
        self.default_rigid_body_diag_inertia = torch.zeros((self.num_bodies,3), dtype=torch.float, device=self.device, requires_grad=False)

        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self.friction = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device,
                                                                  requires_grad=False)
        self.restitution = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device,
                                                                  requires_grad=False)
        if self.cfg.domain_rand.randomize_base_mass:
            self.payload_masses = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device,requires_grad=False)
        if self.cfg.domain_rand.randomize_com:
            self.com_displacements = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device,
                                        requires_grad=False)
        if self.cfg.domain_rand.randomize_base_inertia:
            self.base_inertia_x = torch.ones(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_inertia_y = torch.ones(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_inertia_z = torch.ones(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
        if self.cfg.domain_rand.randomize_link_mass:
            self.link_masses = torch.ones(self.num_envs, self.num_bodies-1, dtype=torch.float, device=self.device,requires_grad=False)
        if self.cfg.domain_rand.randomize_link_com:
            self.link_com_displacements = torch.zeros(self.num_envs, self.num_bodies-1, 3, dtype=torch.float, device=self.device, requires_grad=False)
        if self.cfg.domain_rand.randomize_link_inertia:
            self.link_inertia_x = torch.ones(self.num_envs, self.num_bodies-1, dtype=torch.float, device=self.device, requires_grad=False)
            self.link_inertia_y = torch.ones(self.num_envs, self.num_bodies-1, dtype=torch.float, device=self.device, requires_grad=False)
            self.link_inertia_z = torch.ones(self.num_envs, self.num_bodies-1, dtype=torch.float, device=self.device, requires_grad=False)
        self.total_mass = torch.zeros(self.num_envs,1,device=self.device,requires_grad=False)    
        self.joint_friction_coeffs = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,requires_grad=False)
        self.joint_damping_coeffs = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,requires_grad=False)
        self.joint_armatures = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,requires_grad=False)  
        self.torque_multi = torch.ones(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,
                                          requires_grad=False)
        self.motor_offsets = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,
                                         requires_grad=False)   
        self.com = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        if self.cfg.domain_rand.randomize_pd_gains:
            self.randomized_p_gains = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,
                                            requires_grad=False)
            self.randomized_d_gains = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device,
                                            requires_grad=False)

        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []
        
        # set feet_contact_force sensor
        sensor_pose = gymapi.Transform()
        for name in feet_names:
            sensor_options = gymapi.ForceSensorProperties()
            sensor_options.enable_forward_dynamics_forces = False # for example gravity
            sensor_options.enable_constraint_solver_forces = True # for example contacts
            sensor_options.use_world_frame = False # report forces in world frame (easier to get vertical components)
            index = self.gym.find_asset_rigid_body_index(robot_asset, name)
            self.gym.create_asset_force_sensor(robot_asset, index, sensor_pose, sensor_options)
            
        self.randomize_rigid_body_props(torch.arange(self.num_envs, device=self.device))
        self.randomize_dof_props(torch.arange(self.num_envs, device=self.device))
        for i in range(self.num_envs):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            anymal_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, "anymal", i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, anymal_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, anymal_handle)
            if i == 0:
                for j in range(len(body_props)):
                    self.default_rigid_body_mass[j] = body_props[j].mass
                    com_vec3 = body_props[j].com  # com 是 Vec3 类型
                    self.default_rigid_body_com[j] = torch.tensor([com_vec3.x, com_vec3.y, com_vec3.z], dtype=torch.float, device=self.device)
                    self.default_rigid_body_diag_inertia[j,0] = body_props[j].inertia.x.x
                    self.default_rigid_body_diag_inertia[j,1] = body_props[j].inertia.y.y
                    self.default_rigid_body_diag_inertia[j,2] = body_props[j].inertia.z.z
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, anymal_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(anymal_handle)
        
        self._refresh_actor_rigid_shape_props(torch.arange(self.num_envs, device=self.device))
        self._refresh_actor_dof_props(torch.arange(self.num_envs, device=self.device))

        #acquire feet_indices, penalised_contact_indices and termination_contact_indices
        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])
            
        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])
            
    def _get_env_origins(self):
        """ Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
            Otherwise create a grid.
        """
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            self.env_class = torch.zeros(self.num_envs, device=self.device, requires_grad=False)
            # put robots at the origins defined by the terrain
            max_init_level = self.cfg.terrain.max_init_terrain_level
            if not self.cfg.terrain.curriculum: max_init_level = self.cfg.terrain.num_rows - 1
            self.terrain_levels = torch.randint(0, max_init_level+1, (self.num_envs,), device=self.device)
            self.terrain_types = torch.div(torch.arange(self.num_envs, device=self.device), (self.num_envs/self.cfg.terrain.num_cols), rounding_mode='floor').to(torch.long)
            self.terrain_class = torch.from_numpy(self.terrain.terrain_type).to(self.device).to(torch.float)
            self.env_class[:] = self.terrain_class[self.terrain_levels, self.terrain_types]
            
            self.rough_flat_idx = torch.where((self.env_class == TerrainType.flat.value) | (self.env_class == TerrainType.rough_flat.value))[0]
            self.noflat_idx = torch.where((self.env_class != TerrainType.flat.value) & (self.env_class != TerrainType.rough_flat.value))[0]
            
            stair_values = [TerrainType.stairs_up.value,
                            TerrainType.stairs_down.value,
                            TerrainType.rough_stairs_up.value,
                            TerrainType.rough_stairs_down.value,
                            TerrainType.discrete.value]
            walled_platform_values = [TerrainType.walled_platform.value]
            self.stair_idx = torch.where(torch.isin(self.env_class, torch.tensor(stair_values, device=self.device)))[0]
            self.discrete_idx = torch.where(self.env_class == TerrainType.discrete.value)[0]
            self.nostair_idx = torch.where(~torch.isin(self.env_class, torch.tensor(stair_values, device=self.device)))[0]
            self.nodiscrete_idx = torch.where(self.env_class != TerrainType.discrete.value)[0]
            self.walled_platform_idx = torch.where(torch.isin(self.env_class, torch.tensor(walled_platform_values, device=self.device)))[0]
            self.stairsdown_idx = torch.where(self.env_class == TerrainType.stairs_down.value)[0]
            self.nostairsdown_idx = torch.where(self.env_class != TerrainType.stairs_down.value)[0]
            slope_values = [TerrainType.slope_down.value,
                            TerrainType.slope_up.value,
                            TerrainType.rough_slope_up.value,
                            TerrainType.rough_slope_down.value]
            self.slope_idx = torch.where(torch.isin(self.env_class, torch.tensor(slope_values, device=self.device)))[0]
            self.nowalled_platform_idx = torch.where(self.env_class != TerrainType.walled_platform.value)[0]
            self.max_terrain_level = self.cfg.terrain.num_rows
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # create a grid of robots
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
            self.env_origins[:, 2] = 0.
            self.rough_flat_idx = None

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        self.command_ranges_onroughflat = class_to_dict(self.cfg.commands.ranges_onroughflat)
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt) - 2

        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)
        
    def _draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height lines
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 8, 8, None, color=(1, 1, 0))
        for i in range(self.num_envs):
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            heights = self.terrain_heights_around_root[i].cpu().numpy()
            height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.height_points[i]).cpu().numpy()
            for j in range(heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose) 
        sphere_geom_feet = gymutil.WireframeSphereGeometry(0.005, 4, 4, None, color=(1, 0, 0))
        for i in range(self.num_envs):
            feet_heights = self.terrain_heights_around_feet[i].cpu().numpy()
            feet_height_points = quat_apply_yaw(self.base_quat[i].repeat(1, self.num_feet_height_points * self.num_feet), self.feet_height_points[i]).cpu().numpy() + \
                self.rigid_body_state[i, self.feet_indices, :3].repeat(1,self.num_feet_height_points,1).cpu().numpy()
            for j in range(feet_height_points.shape[1]):
                x = feet_height_points[0, j, 0]
                y = feet_height_points[0, j, 1]
                z = feet_heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom_feet, self.gym, self.viewer, self.envs[i], sphere_pose)

    def _init_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        """
        y = torch.tensor(self.cfg.terrain.measured_points_around_root_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_around_root_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points
    
    def _init_feet_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        """
        y = torch.tensor(self.cfg.terrain.measured_points_around_feet_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_around_feet_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_feet_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_feet_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        points = points.repeat(1, self.num_feet, 1)
        return points

    def _get_terrain_heights_around_root(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_height_points), self.height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_height_points), self.height_points) + (self.root_states[:, :3]).unsqueeze(1)

        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
    def _get_terrain_heights_around_feet(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_feet_height_points * self.num_feet, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_feet_height_points * self.num_feet), self.feet_height_points[env_ids]) + self.rigid_body_state[env_ids, self.feet_indices, :3].repeat(1,self.num_feet_height_points,1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_feet_height_points * self.num_feet), self.feet_height_points) + self.rigid_body_state[:, self.feet_indices, :3].repeat(1,self.num_feet_height_points,1)

        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
    
    #------------ reward functions----------------
    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])
    
    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)
    
    def _reward_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.terrain_heights_around_root, dim=1)
        return torch.square(base_height - self.cfg.rewards.base_height_target)
    
    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=1)
    
    def _reward_base_acc(self):
        last_base_lin_vel = self.last_base_lin_vel[:,:3]
        reward = torch.square(self.base_lin_vel - last_base_lin_vel).sum(dim=1)
        return reward

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)
    
    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)
    
    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)
    
    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf
    
    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)
    
    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw) 
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error/self.cfg.rewards.tracking_sigma)

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum(torch.clip(self.feet_air_time - 0.5, max=0) * first_contact, dim=1) # reward only on first contact with the ground
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1 #no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime
    
    def _reward_stumble(self):
        # Penalize feet hitting vertical surfaces
        return torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1)

    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        # sensor_force = self.sensor_forces[:, :]
        reward = torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1)-self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)    
        return reward 
    def _reward_foot_clearance(self):
        feet_vel = self.rigid_body_state[:, self.feet_indices, 7:9]
        feet_pos_height = self.rigid_body_state[:, self.feet_indices, 2] - torch.mean(self.terrain_heights_around_root,dim=1, keepdim=True)
        return torch.exp(-(torch.square(feet_pos_height - self.cfg.rewards.toe_height_target) * torch.norm(feet_vel,dim=-1)).sum(dim=1).squeeze(-1))

    def _reward_foot_clearance(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        return torch.sum(height_error * foot_leteral_vel, dim=1)
        
    def _reward_action_smoothness(self):
        """
        Encourages smoothness in the robot's actions by penalizing large differences between consecutive actions.
        This is important for achieving fluid motion and reducing mechanical stress.
        """
        return torch.sum(torch.square(self.actions + self.last_last_actions - 2 * self.last_actions), dim=1)
    def _reward_move_feet(self):
        feet_vel = self.rigid_body_state[:, self.feet_indices, 7:9]
        cond = (torch.norm(self.commands[:,:3],dim=-1) > 0.2).int()
        return (torch.sum(torch.norm(feet_vel,dim=-1),dim=-1) < 0.1).int() * cond
    def _reward_joint_power(self):
        return torch.sum(torch.abs(self.torques) * torch.abs(self.dof_vel), dim=1)
    
    def _reward_power_dist(self):
        # return torch.square(torch.var(torch.abs(self.torques * self.dof_vel), dim=1))
        return torch.var(torch.abs(self.torques * self.dof_vel), dim=1)
    
    
    def _reward_hip_vel_limit(self):
        dof_idx = self.cfg.asset.hip_idx
        dof_vel = self.dof_vel[:,dof_idx].abs()
        upper_bound = self.cfg.asset.dof_vel_limit[0] * self.cfg.asset.soft_dof_vel_limit
        upper_1 = (dof_vel - upper_bound).clip(min=0.)
        upper_2 = dof_vel > upper_bound
        reward_1 = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.2
        return reward_1

    def _reward_thigh_vel_limit(self):
        dof_idx = self.cfg.asset.thigh_idx
        dof_vel = self.dof_vel[:,dof_idx].abs()
        upper_bound = self.cfg.asset.dof_vel_limit[1] * self.cfg.asset.soft_dof_vel_limit
        upper_1 = (dof_vel - upper_bound).clip(min=0.)
        upper_2 = dof_vel > upper_bound
        reward_1 = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.2
        return reward_1

    def _reward_calf_vel_limit(self):
        dof_idx = self.cfg.asset.calf_idx
        dof_vel = self.dof_vel[:,dof_idx].abs()
        upper_bound = self.cfg.asset.dof_vel_limit[2] * self.cfg.asset.soft_dof_vel_limit
        upper_1 = (dof_vel - upper_bound).clip(min=0.)
        upper_2 = dof_vel > upper_bound
        reward_1 = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.2
        return reward_1

    def _reward_hip_torque_limit(self):
        dof_idx = self.cfg.asset.hip_idx
        dof_torque = self.torques[:,dof_idx].abs()
        upper_bound = self.cfg.asset.torque_limit[0] * self.cfg.asset.soft_torque_limit
        upper_1 = (dof_torque - upper_bound).clip(min=0.)
        upper_2 = dof_torque > upper_bound
        reward_1 = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.5
        return reward_1

    def _reward_thigh_torque_limit(self):
        dof_idx = self.cfg.asset.thigh_idx
        dof_torque = self.torques[:,dof_idx].abs()
        upper_bound = self.cfg.asset.torque_limit[1] * self.cfg.asset.soft_torque_limit
        upper_1 = (dof_torque - upper_bound).clip(min=0.)
        upper_2 = dof_torque > upper_bound
        reward_1 = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.5
        return reward_1

    def _reward_calf_torque_limit(self):
        dof_idx = self.cfg.asset.calf_idx
        dof_torque = self.torques[:,dof_idx].abs()
        upper_bound = self.cfg.asset.torque_limit[2] * self.cfg.asset.soft_torque_limit
        upper_1 = (dof_torque - upper_bound).clip(min=0.)
        upper_2 = dof_torque > upper_bound
        reward_1 = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.5
        return reward_1
    
    def _reward_hip_power_limit(self):
        dof_idx = self.cfg.asset.hip_idx
        dof_power = self.torques[:,dof_idx].abs() * self.dof_vel[:,dof_idx].abs()
        upper_bound = self.cfg.asset.power_limit[0] * self.cfg.asset.soft_power_limit
        upper_1 = (dof_power - upper_bound).clip(min=0.)
        upper_2 = dof_power > upper_bound
        reward_1 = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.5
        return reward_1

    def _reward_thigh_power_limit(self):
        dof_idx = self.cfg.asset.thigh_idx
        dof_power = self.torques[:,dof_idx].abs() * self.dof_vel[:,dof_idx].abs()
        upper_bound = self.cfg.asset.power_limit[1] * self.cfg.asset.soft_power_limit
        upper_1 = (dof_power - upper_bound).clip(min=0.)
        upper_2 = dof_power > upper_bound
        reward_1 = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.5
        return reward_1

    def _reward_calf_power_limit(self):
        dof_idx = self.cfg.asset.calf_idx
        dof_power = self.torques[:,dof_idx].abs() * self.dof_vel[:,dof_idx].abs()
        upper_bound = self.cfg.asset.power_limit[2] * self.cfg.asset.soft_power_limit
        upper_1 = (dof_power - upper_bound).clip(min=0.)
        upper_2 = dof_power > upper_bound
        reward_1 = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.5
        return reward_1
    
    def _reward_hip_vel(self):
        # Penalize dof velocities
        return torch.mean(torch.square(self.dof_vel[:,self.cfg.asset.hip_idx]), dim=1)

    def _reward_thigh_vel(self):
        # Penalize dof velocities
        return torch.mean(torch.square(self.dof_vel[:,self.cfg.asset.thigh_idx]), dim=1)

    def _reward_calf_vel(self):
        # Penalize dof velocities
        return torch.mean(torch.square(self.dof_vel[:,self.cfg.asset.calf_idx]), dim=1)
    
    def _reward_hip_torque(self):
        dof_idx = self.cfg.asset.hip_idx
        dof_torque = self.torques[:,dof_idx].square()
        reward_1 = torch.mean(dof_torque,dim=1)
        return reward_1

    def _reward_thigh_torque(self):
        dof_idx = self.cfg.asset.thigh_idx
        dof_torque = self.torques[:,dof_idx].square()
        reward_1 = torch.mean(dof_torque,dim=1)
        return reward_1

    def _reward_calf_torque(self):
        dof_idx = self.cfg.asset.calf_idx
        dof_torque = self.torques[:,dof_idx].square()
        reward_1 = torch.mean(dof_torque,dim=1)
        return reward_1
    
    def _reward_hip_power(self):
        dof_idx = self.cfg.asset.hip_idx
        dof_power = self.torques[:,dof_idx].square() * self.dof_vel[:,dof_idx].square()
        reward_1 = torch.mean(dof_power,dim=1)
        return reward_1

    def _reward_thigh_power(self):
        dof_idx = self.cfg.asset.thigh_idx
        dof_power = self.torques[:,dof_idx].square() * self.dof_vel[:,dof_idx].square()
        reward_1 = torch.mean(dof_power,dim=1)
        return reward_1

    def _reward_calf_power(self):
        dof_idx = self.cfg.asset.calf_idx
        dof_power = self.torques[:,dof_idx].square() * self.dof_vel[:,dof_idx].square()
        reward_1 = torch.mean(dof_power,dim=1)
        return reward_1
