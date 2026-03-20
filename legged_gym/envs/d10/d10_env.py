import numpy as np
from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float
from legged_gym.utils.helpers import class_to_dict
import torch
from legged_gym.envs.base.legged_robot import LeggedRobot
from ..base.legged_robot_config import LeggedRobotCfg
class D10Env(LeggedRobot):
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
    def compute_phase(self):
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        if self.cfg.commands.if_step:
            self.phase = (self.phase_length_buf * self.dt / self.cfg.rewards.cycle_time + self.gait_start) % 1
        else:
            self.phase_length_buf[stand_command] = 0
            self.phase = (self.phase_length_buf * self.dt / self.cfg.rewards.cycle_time + self.gait_start) * (~stand_command) % 1

        phase_bar = torch.cat((self.phase.unsqueeze(1),
                              (self.phase + 0.5).remainder(1).unsqueeze(1),
                              (self.phase + 0.5).remainder(1).unsqueeze(1),
                               self.phase.unsqueeze(1),
                              ),dim=1)
        
        self.phase_bar = torch.where(phase_bar<=self.swing_ratio,
                                     phase_bar * 0.5 / self.swing_ratio,
                                     0.5 + (phase_bar-self.swing_ratio) * 0.5 / (1-self.swing_ratio)) 
    def post_physics_step(self):
        """ check terminations, compute observations and rewards
            calls self._post_physics_step_callback() for common computations 
            calls self._draw_debug_vis() if needed
        """
        self._post_physics_step_callback()
        
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)

        # prepare quantities
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.base_euler_xyz = self.quaternion_to_euler(self.base_quat)
        
        # Convert feet velocity from world frame to robot body frame
        # feet_vel shape: (num_envs, num_feet, 6) - [lin_vel(3), ang_vel(3)]
        feet_vel_world = self.rigid_body_state[:, self.feet_indices, 7:10]  # linear velocity in world frame
        base_quat_expand = self.base_quat.unsqueeze(1).expand(-1, self.num_feet, -1).reshape(-1, 4)
        feet_vel_world_expand = feet_vel_world.reshape(-1, 3)
        feet_vel_body_expand = quat_rotate_inverse(base_quat_expand, feet_vel_world_expand)
        self.feet_vel = feet_vel_body_expand.reshape(self.num_envs, self.num_feet, 3)
        
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.phase_length_buf += 1
        
        
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        
        self._update_stand_command()
        self._update_platform_command()

        self.process_heading_command()
        if self.cfg.terrain.measure_heights:
            self.terrain_heights_around_root = self._get_terrain_heights_around_root()
            self.terrain_heights_around_feet = self._get_terrain_heights_around_feet()
        self.compute_phase()
        self.get_Cdes()
        self.compute_ref_state()   
        self.compute_observations() 
        self.old_phase[:] = torch.clone(self.phase[:])
        self.last_last_actions[:] = torch.clone(self.last_actions[:])
        self.last_last_dof_vel[:] = torch.clone(self.last_dof_vel[:])
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_feet_vel[:] = self.feet_vel[:]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

        return env_ids

    def process_heading_command(self):
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            if self.step_out_flat_flag:
                heading = torch.atan2(forward[self.noflat_idx, 1], forward[self.noflat_idx, 0])
                self.commands[self.noflat_idx, 2] = torch.clip(0.5*wrap_to_pi(self.commands[self.noflat_idx, 3] - heading), -1., 1.)
            else:
                heading = torch.atan2(forward[:, 1], forward[:, 0])
                self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 3] - heading), -1., 1.)
                
    def _update_stand_command(self):
        # Update nostair environments
        t = self.episode_length_buf[self.nostair_idx] * self.dt
        nostair_in_stand = torch.zeros(len(self.nostair_idx), dtype=torch.bool, device=self.device)
        for tr in self.cfg.commands.stand_time_nostair:
            nostair_in_stand |= (t >= tr[0]) & (t < tr[1])
        
        entering = nostair_in_stand & ~self.last_nostair_in_stand
        self.original_commands[self.nostair_idx[entering]] = self.commands[self.nostair_idx[entering]]
        
        leaving = ~nostair_in_stand & self.last_nostair_in_stand
        self.commands[self.nostair_idx[leaving], :3] = self.original_commands[self.nostair_idx[leaving], :3]
        
        self.commands[self.nostair_idx[nostair_in_stand], :3] = 0
        self.last_nostair_in_stand = nostair_in_stand
        
        # Update stair environments
        t = self.episode_length_buf[self.stair_idx] * self.dt
        stair_in_stand = torch.zeros(len(self.stair_idx), dtype=torch.bool, device=self.device)
        for tr in self.cfg.commands.stand_time_stair:
            stair_in_stand |= (t >= tr[0]) & (t < tr[1])
        
        entering = stair_in_stand & ~self.last_stair_in_stand
        self.original_commands[self.stair_idx[entering]] = self.commands[self.stair_idx[entering]]
        
        leaving = ~stair_in_stand & self.last_stair_in_stand
        self.commands[self.stair_idx[leaving], :3] = self.original_commands[self.stair_idx[leaving], :3]
        
        self.commands[self.stair_idx[stair_in_stand], :3] = 0
        self.last_stair_in_stand = stair_in_stand
    
    def _update_platform_command(self):
        self.commands[self.walled_platform_idx,0] = torch_rand_float(0.5,0.8, (len(self.walled_platform_idx), 1), device=self.device).squeeze(1)
        self.commands[self.walled_platform_idx,1:3] *= 0
        
        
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
        
        # reset robot states               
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

        # reset command
        if self.step_out_flat_flag:
            mask_rough_flat = torch.isin(env_ids,self.rough_flat_idx)
            rough_flat_env_ids = env_ids[mask_rough_flat]
            self._resample_commands_onroughflat(rough_flat_env_ids)
            # self.reinforce_low_command(rough_flat_env_ids)
            # Update original_commands after resampling
            self.original_commands[rough_flat_env_ids, :] = self.commands[rough_flat_env_ids, :]
            
            mask_noflat = ~torch.isin(env_ids,self.rough_flat_idx)
            noflat_env_ids = env_ids[mask_noflat]
            self._resample_commands(noflat_env_ids)
            # Update original_commands after resampling
            self.original_commands[noflat_env_ids, :] = self.commands[noflat_env_ids, :]
        else:
            self._resample_commands(env_ids)
            # Update original_commands after resampling
            self.original_commands[env_ids, :] = self.commands[env_ids, :]
            
        self._update_swing_ratio(env_ids)

        # Randomize joint parameters:
        self.randomize_dof_props(env_ids)
        self._refresh_actor_dof_props(env_ids)
        self.randomize_lag_props(env_ids)
        
        # reset buffers
        self.last_last_actions[env_ids] = 0.
        self.last_last_dof_vel[env_ids] = 0.
        self.last_feet_vel[env_ids] = 0.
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
        feet_vel_world = self.rigid_body_state[env_ids][:, self.feet_indices, 7:10]
        base_quat_expand = self.base_quat[env_ids].unsqueeze(1).expand(-1, self.num_feet, -1).reshape(-1, 4)
        feet_vel_world_expand = feet_vel_world.reshape(-1, 3)
        feet_vel_body_expand = quat_rotate_inverse(base_quat_expand, feet_vel_world_expand)
        self.feet_vel[env_ids] = feet_vel_body_expand.reshape(len(env_ids), self.num_feet, 3)
        self.last_feet_vel[env_ids] = 0.
        self.phase_length_buf[env_ids] = 0
        self.gait_start[env_ids] = torch.randint(0, 2, (len(env_ids),)).to(self.device)*0.5
        feet_z = self.rigid_body_state[:,self.feet_indices, 2]
        self.last_feet_z[env_ids] = feet_z[env_ids]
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
            self.extras["episode"]["max_command_x_rflat"] = self.command_ranges_onroughflat["lin_vel_x"][1]
            self.extras["episode"]["max_command_y_rflat"] = self.command_ranges_onroughflat["lin_vel_y"][1]
            self.extras["episode"]["max_command_yaw_rflat"] = self.command_ranges_onroughflat["ang_vel_yaw"][1]

        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
        
    def _update_swing_ratio(self, env_ids):
        commands_x = self.commands[env_ids, 0:1].abs()

        self.swing_ratio[env_ids, :] = torch.where(
            (commands_x > 1.5) & (commands_x <= 2.0),
            torch.ones(len(env_ids), 1, device=self.device, dtype=torch.float)*0.55,
            self.swing_ratio[env_ids, :])

        self.swing_ratio[env_ids, :] = torch.where(
            (commands_x > 2.0) & (commands_x <= 2.5),
            torch.ones(len(env_ids), 1,  device=self.device, dtype=torch.float)*0.6,
            self.swing_ratio[env_ids, :])
        
        self.swing_ratio[env_ids, :] = torch.where(
            commands_x > 2.5,
            torch.ones(len(env_ids), 1, device=self.device, dtype=torch.float)*0.65,
            self.swing_ratio[env_ids, :])
        
        self.commands[env_ids,1:2] = torch.where(
            commands_x > 1.5,
            torch_rand_float(-0.15,0.15,(len(env_ids),1),device=self.device),
            self.commands[env_ids,1:2])
        
        low_yaw_command = torch.rand_like(commands_x) < 0.4
        self.commands[env_ids,2:3] = torch.where(
            (commands_x > 1.5) | low_yaw_command,
            torch_rand_float(-0.8,0.8,(len(env_ids),1),device=self.device),
            self.commands[env_ids,2:3])  
             
    def get_scale_shift(self,range):
        scale = 2. / (range[1] - range[0])
        shift = (range[1] + range[0]) / 2.
        return scale, shift    
    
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
            self.lagged_base_ang_vel = self.base_ang_vel
            self.lagged_projected_gravity = self.projected_gravity
            
        self.obs_buf = torch.cat((  torch.sin(2 * torch.pi * self.phase).unsqueeze(1),                                      # 1
                                    torch.cos(2 * torch.pi * self.phase).unsqueeze(1),                                      # 1
                                    self.commands[:, :3] * self.commands_scale,                                             # 3
                                    (self.lagged_dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,                 # 12
                                    self.lagged_dof_vel * self.obs_scales.dof_vel,                                          # 12
                                    self.actions,                                                                           # 12
                                    self.lagged_base_ang_vel * self.obs_scales.ang_vel,                                     # 3
                                    self.lagged_projected_gravity                                                           # 3
                                    ),dim=-1)                 
        
        privileged_obs_buf = torch.cat((self.obs_buf,
                                        (self.ref_dof_pos - self.dof_pos)*self.obs_scales.dof_pos,                                      #12
                                        self.base_lin_vel * self.obs_scales.lin_vel,                                                    # 3 
                                        self.rand_push_force[:, :2],                                                                    # 2
                                        self.rand_push_torque,                                                                          # 3
                                        self.friction,                                                                                  # 1
                                        self.restitution,                                                                               # 1
                                        (self.cdes < 0.2).float() ,                                                                     # 4
                                        self.total_mass*self.obs_scales.mass,                                                           # 1
                                        ), dim=-1)

        height_buf = []
        if self.cfg.env.using_feet_height:
            ground_height = self.terrain_heights_around_feet[:, self.feet_height_idx]
            feet_height = self.rigid_body_state[:, self.feet_indices, 2] - self.cfg.rewards.foot_radius - ground_height
            height_buf.append(feet_height) 
        if self.cfg.env.using_root_height:
            root_height = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.terrain_heights_around_feet[:,self.feet_height_idx].mean(dim=1,keepdim=True), -1, 1.) * self.obs_scales.height_measurements
            height_buf.append(root_height)
        if self.cfg.env.using_terrain_height_around_feet:
            terrain_heights_around_feet = torch.clip(self.rigid_body_state[:,self.feet_indices,2].repeat(1,self.num_feet_height_points) - self.terrain_heights_around_feet, -1, 1.) * self.obs_scales.height_measurements
            height_buf.append(terrain_heights_around_feet)
        terrain_heights_around_root = torch.clip(self.root_states[:, 2].unsqueeze(1) - self.cfg.rewards.base_height_target - self.terrain_heights_around_root, -1, 1.) * self.obs_scales.height_measurements
        height_buf.append(terrain_heights_around_root)
        
        heights = torch.cat(height_buf, dim=1)
        self.privileged_history.appendleft(privileged_obs_buf)
        self.privileged_obs_buf = torch.cat([self.privileged_history[i] for i in range(self.cfg.env.critic_obs_hist_steps)], dim=1)
        self.height_history.appendleft(heights)
        self.terrain_obs_buf = torch.cat([self.height_history[i] for i in range(self.cfg.env.critic_obs_hist_steps)], dim=1)

        # add noise if needed
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec[:47]
            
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
        noise_vec[:2] = 0
        noise_vec[2:5] = 0
        noise_vec[5:17] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[17:29] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[29:41] = 0
        noise_vec[41:44] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[44:47] = noise_scales.gravity * noise_level
        return noise_vec
    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        """
        super()._init_buffers()
        self.phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.old_phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.phase_bar = torch.zeros((self.num_envs,4), device=self.device, dtype=torch.float)
        self.cdes = torch.zeros((self.num_envs,4), device=self.device, dtype=torch.float)
        self.phase_length_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long)
        self.gait_start = torch.randint(0, 2, (self.num_envs,)).to(self.device)*0.5
        self.last_feet_z = torch.zeros((self.num_envs, 4), device=self.device)
        self.feet_height = torch.zeros((self.num_envs, 4), device=self.device)
        self.ref_dof_pos = torch.zeros((self.num_envs, self.num_actions), device=self.device)    
        self.debug_viz = self.cfg.terrain.debug_viz
        self.swing_ratio = torch.ones(self.num_envs,1,device=self.device) * self.cfg.commands.swing_ratio
        self.feet_vel = torch.zeros(self.num_envs, self.num_feet, 3, device=self.device, dtype=torch.float)
        self.last_feet_vel = torch.zeros(self.num_envs, self.num_feet, 3, device=self.device, dtype=torch.float)
        self.last_feet_contact = self.contact_forces[:,self.feet_indices, 2] > 5
        self.robot_para = torch.tensor(self.cfg.asset.robot_para,device=self.device).unsqueeze(0).repeat(self.num_envs,1)
        
        # Find calf body indices from penalised_contact_indices
        # Get body names from the actor to identify which indices correspond to calf
        body_names = self.gym.get_actor_rigid_body_names(self.envs[0], self.actor_handles[0])
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        
        # Find calf indices in penalised_contact_indices
        self.calf_contact_indices = []
        for i, name in enumerate(penalized_contact_names):
            if "calf" in name.lower():
                self.calf_contact_indices.append(i)
        self.calf_contact_indices = torch.tensor(self.calf_contact_indices, dtype=torch.long, device=self.device)
        
        # Store original commands to restore after stand_time
        self.original_commands = torch.zeros_like(self.commands)
        # Track previous stand_time state to detect transitions
        self.last_nostair_in_stand = torch.zeros(len(self.nostair_idx), dtype=torch.bool, device=self.device)
        self.last_stair_in_stand = torch.zeros(len(self.stair_idx), dtype=torch.bool, device=self.device)

    def compute_ref_state(self):
        sin_pos = torch.sin(2 * torch.pi * self.phase_bar) * (self.phase_bar < 0.5)
        
        self.ref_dof_pos = torch.zeros_like(self.dof_pos)
        scale = self.cfg.rewards.target_joint_pos_scale

        self.ref_dof_pos[:, self.cfg.asset.thigh_idx] = sin_pos * scale[0]
        self.ref_dof_pos[:, self.cfg.asset.calf_idx] = sin_pos * scale[1]
        self.ref_dof_pos += self.default_dof_pos
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        self.ref_dof_pos[stand_command] = self.default_dof_pos.clone()   
# ============================================== build reward functions =============================================== #    
    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        rew = torch.square(self.base_lin_vel[:, 2])
        # rew[self.noflat_idx] *= 0.2
        return rew
    
    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        r = torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)
        # r[self.stair_idx] *= 0.
        return r
    
    def _reward_orientation(self):
        # Penalize non flat base orientation
        rew = torch.sum(2*torch.square(self.projected_gravity[:, :2]), dim=1)
        rew[self.noflat_idx] *= 0
        return rew

    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.terrain_heights_around_root, dim=1)
        rew = torch.square(base_height - self.cfg.rewards.base_height_target)
        # rew[self.discrete_idx] *= 0.8
        rew[self.stair_idx]*=2
        rew[self.walled_platform_idx] *= 0.
        return rew
    
    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

    def _reward_dof_acc_calf(self):
        # Penalize dof accelerations
        reward = torch.sum(torch.square((self.last_dof_vel[:,self.cfg.asset.calf_idx] - self.dof_vel[:,self.cfg.asset.calf_idx]) / self.dt), dim=1)
        reward[self.noflat_idx] *= 0.5
        return reward
    
    def _reward_joint_power(self):
        return torch.sum((torch.abs(self.dof_vel)*torch.abs(self.torques)),dim=1)
    
    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)
    
    def _reward_calf_vel_rate(self):
        return torch.sum(torch.square(self.last_dof_vel[:,self.cfg.asset.calf_idx]-self.dof_vel[:,self.cfg.asset.calf_idx] ), dim=1)
    
    def _reward_feet_impact(self):
        """
        奖励脚的接触力度，惩罚脚的接触力度过大
        这有助于减少脚的摩擦，提高运动的稳定性
        """
        # 获取脚的接触力度
        feet_contact_forces = self.contact_forces[:, self.feet_indices, 2]

        feet_velocity_z = self.rigid_body_state[:, self.feet_indices, 9].clip(max=0.0)

        contact_velocity_z = feet_velocity_z * feet_contact_forces 

        contact_vel_squared = torch.square(contact_velocity_z)

        # 获取当前脚接触状态
        current_feet_contact = feet_contact_forces > 5.0

        # 检测新的接触事件（当前接触但上一帧未接触）
        first_feet_contact = current_feet_contact & (~self.last_feet_contact)

        first_contact_vel_squared = torch.where(first_feet_contact, contact_vel_squared, torch.zeros_like(contact_vel_squared))

        # 对两个脚的惩罚求和
        contact_vel_penalty = torch.sum(first_contact_vel_squared, dim=1)

        reward = torch.exp(-contact_vel_penalty * 0.00005)

        reward = torch.where(contact_vel_penalty > 1.0, reward, torch.zeros_like(reward))

        self.last_feet_contact = current_feet_contact
        return reward
    
    def _reward_collision(self):
        # Penalize collisions on selected bodies
        reward = torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 5), dim=1)
        reward[self.discrete_idx] *= 0.1
        reward[self.stairsdown_idx] *= 0.1
        return reward
    
    def _reward_collision_calf(self):
        # Penalize forward collisions on calf bodies (in robot body frame)
        # Check if calf indices exist
        if len(self.calf_contact_indices) == 0:
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        
        # Get calf contact forces in world frame
        calf_contact_forces_world = self.contact_forces[:, self.penalised_contact_indices[self.calf_contact_indices], :]
        
        # Convert to robot body frame
        # calf_contact_forces_world shape: (num_envs, num_calf_bodies, 3)
        num_calf_bodies = calf_contact_forces_world.shape[1]
        base_quat_expand = self.base_quat.unsqueeze(1).expand(-1, num_calf_bodies, -1).reshape(-1, 4)
        calf_contact_forces_world_expand = calf_contact_forces_world.reshape(-1, 3)
        calf_contact_forces_body_expand = quat_rotate_inverse(base_quat_expand, calf_contact_forces_world_expand)
        calf_contact_forces_body = calf_contact_forces_body_expand.reshape(self.num_envs, num_calf_bodies, 3)
        
        # Only penalize forward (positive x-direction) collisions
        forward_collision_forces = calf_contact_forces_body[:, :, 0].clip(max=0.0)  # x-direction in body frame
        reward = torch.sum(1.*(forward_collision_forces > 0.1), dim=1)
        # reward[self.discrete_idx] *= 0.2
        return reward
        
    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf
    
    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        # print(out_of_limits)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_hip_pos_limit(self):
        dof_idx = self.cfg.asset.hip_idx
        dof_pos = self.dof_pos[:,dof_idx]
        lowwer_bound = self.dof_pos_limits[dof_idx,0]
        upper_bound = self.dof_pos_limits[dof_idx,1]
        lowwer_1 = (lowwer_bound - dof_pos).clip(min=0.)
        lowwer_2 = dof_pos < lowwer_bound
        upper_1 = (dof_pos - upper_bound).clip(min=0.)
        upper_2 = dof_pos > upper_bound
        reward_lowwer = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.002
        reward_upper = torch.sum(lowwer_1.square(),dim=1) + torch.sum(lowwer_2,dim=1) * 0.002
        rew = reward_lowwer + reward_upper
        return rew

    def _reward_thigh_pos_limit(self):
        dof_idx = self.cfg.asset.thigh_idx
        dof_pos = self.dof_pos[:,dof_idx]
        lowwer_bound = self.dof_pos_limits[dof_idx,0]
        upper_bound = self.dof_pos_limits[dof_idx,1]
        lowwer_1 = (lowwer_bound - dof_pos).clip(min=0.)
        lowwer_2 = dof_pos < lowwer_bound
        upper_1 = (dof_pos - upper_bound).clip(min=0.)
        upper_2 = dof_pos > upper_bound
        reward_lowwer = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.002
        reward_upper = torch.sum(lowwer_1.square(),dim=1) + torch.sum(lowwer_2,dim=1) * 0.002
        rew = reward_lowwer + reward_upper
        return rew

    def _reward_calf_pos_limit(self):
        dof_idx = self.cfg.asset.calf_idx
        dof_pos = self.dof_pos[:,dof_idx]
        lowwer_bound = self.dof_pos_limits[dof_idx,0]
        upper_bound = self.dof_pos_limits[dof_idx,1]
        lowwer_1 = (lowwer_bound - dof_pos).clip(min=0.)
        lowwer_2 = dof_pos < lowwer_bound
        upper_1 = (dof_pos - upper_bound).clip(min=0.)
        upper_2 = dof_pos > upper_bound
        reward_lowwer = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.002
        reward_upper = torch.sum(lowwer_1.square(),dim=1) + torch.sum(lowwer_2,dim=1) * 0.002
        rew = reward_lowwer + reward_upper
        return rew
    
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
        upper_bound = 6
        upper_1 = (dof_vel - upper_bound).clip(min=0.)
        upper_2 = dof_vel > upper_bound
        reward_1 = torch.sum(upper_1.square(),dim=1) + torch.sum(upper_2,dim=1) * 0.2
        return reward_1

    def _reward_calf_vel(self):
        self.calf_vel = torch.clamp(self.dof_vel[:,self.cfg.asset.calf_idx], min=0.0)
        reward = torch.sum(torch.square(self.calf_vel), dim=1)
        return reward
        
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
    
    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        stand_flag = torch.norm(self.commands, dim=1,keepdim=True) <= self.cfg.commands.stand_com_threshold
        commands = torch.where(stand_flag,
                               torch.zeros_like(self.commands),
                               self.commands
                                )
        lin_vel_error = torch.sum(torch.square(commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        rew = torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)
        return rew
    
    def _reward_tracking_lin_vel_y(self):
        # Tracking of linear velocity commands (xy axes)
        stand_flag = torch.norm(self.commands, dim=1,keepdim=True) <= self.cfg.commands.stand_com_threshold
        commands = torch.where(stand_flag,
                               torch.zeros_like(self.commands),
                               self.commands
                                )
        lin_vel_error = torch.sum(torch.square(commands[:, 1:2] - self.base_lin_vel[:, 1:2]), dim=1)
        rew = torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)
        return rew
    
    def _reward_tracking_liny_vel(self):
        # Tracking of linear velocity commands (xy axes)
        stand_flag = torch.norm(self.commands, dim=1,keepdim=True) <= self.cfg.commands.stand_com_threshold
        commands = torch.where(stand_flag,
                               torch.zeros_like(self.commands),
                               self.commands
                                )
        lin_vely_error = torch.sum(torch.square(commands[:, 1:2] - self.base_lin_vel[:, 1:2]), dim=1)
        rew = torch.exp(-lin_vely_error/self.cfg.rewards.tracking_sigma)
        return rew
    
    def _reward_tracking_lin_vel_stair(self):
        # Tracking of linear velocity commands (xy axes)
        stand_flag = torch.norm(self.commands, dim=1,keepdim=True) <= self.cfg.commands.stand_com_threshold
        commands = torch.where(stand_flag,
                               torch.zeros_like(self.commands),
                               self.commands
                                )
        lin_vel_error = torch.sum(torch.square(commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        rew = torch.exp(-lin_vel_error*6)
        rew[self.nostair_idx] = 0
        return rew
    
    def _reward_tracking_lin_vel_discrete(self):
        # Tracking of linear velocity commands (xy axes)
        stand_flag = torch.norm(self.commands, dim=1,keepdim=True) <= self.cfg.commands.stand_com_threshold
        commands = torch.where(stand_flag,
                               torch.zeros_like(self.commands),
                               self.commands
                                )
        lin_vel_error = torch.sum(torch.square(commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        rew = torch.exp(-lin_vel_error*5)
        rew[self.nodiscrete_idx] = 0
        return rew
    

    
    def _reward_tracking_ang_vel_stair(self):
        # Tracking of linear velocity commands (xy axes)
        stand_flag = torch.norm(self.commands, dim=1,keepdim=True) <= self.cfg.commands.stand_com_threshold
        commands = torch.where(stand_flag,
                               torch.zeros_like(self.commands),
                               self.commands
                                )
        ang_vel_error = torch.abs(torch.square(commands[:, 2] - self.base_lin_vel[:, 2]))
        rew = torch.exp(-ang_vel_error*7) + torch.exp(-self.base_lin_vel[:, 2].abs()*5)
        rew[self.nostair_idx] *= 0
        return rew
    
    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw) 
        stand_flag = torch.norm(self.commands, dim=1,keepdim=True) <= self.cfg.commands.stand_com_threshold
        commands = torch.where(stand_flag,
                               torch.zeros_like(self.commands),
                               self.commands
                                )
        ang_vel_error = torch.square(commands[:, 2] - self.base_ang_vel[:, 2])
        rew = torch.exp(-ang_vel_error/0.15)
        # rew[self.noflat_idx] *= 0.3
        return rew
    
    def _reward_tracking_lin_vel_flat(self):
        # Tracking of angular velocity commands (yaw) 
        stand_flag = torch.norm(self.commands, dim=1,keepdim=True) <= self.cfg.commands.stand_com_threshold
        commands = torch.where(stand_flag,
                               torch.zeros_like(self.commands),
                               self.commands
                                )
        lin_vel_error = torch.square(commands[:, 0] - self.base_lin_vel[:, 0])
        rew = torch.exp(-lin_vel_error * 4)
        rew[self.noflat_idx] *= 0.0
        k = self.num_envs / len(self.rough_flat_idx)
        rew *= k
        return rew
    
    def _reward_tracking_ang_vel_flat(self):
        # Tracking of angular velocity commands (yaw) 
        stand_flag = torch.norm(self.commands, dim=1,keepdim=True) <= self.cfg.commands.stand_com_threshold
        commands = torch.where(stand_flag,
                               torch.zeros_like(self.commands),
                               self.commands
                                )
        ang_vel_error = torch.square(commands[:, 2] - self.base_ang_vel[:, 2])
        # rew = torch.exp(-ang_vel_error * 6)
        rew = self.C_alpha_beta_sigma_torch(ang_vel_error, 1, 10, 0.04)
        rew[self.noflat_idx] *= 0.0
        k = self.num_envs / len(self.rough_flat_idx)
        rew *= k
        return rew

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1) # reward only on first contact with the ground
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1 #no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime
    
    def _reward_feet_stumble(self):
        # Penalize feet hitting vertical surfaces
        rew = torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1).float()       
        return rew
    
    def _reward_feet_stumble_stair(self):
        # Penalize feet hitting vertical surfaces
        rew = torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1).float() 

        rew[self.stair_idx]*=2      
        return rew

    def _reward_default_hip_pos(self):
        # Penalize hip dof pos too far from default value
        hip_pos = self.dof_pos[:,self.cfg.asset.hip_idx]
        reward = torch.sum(torch.square(hip_pos - self.default_dof_pos[:,self.cfg.asset.hip_idx]),dim=1)
        
        command_y_yaw = torch.abs(self.commands[:, 1]) + torch.abs(self.commands[:, 2])

        command_factor = torch.where(
                command_y_yaw <= 3.0,
                1.0 / (1.0 + command_y_yaw * 2),
                torch.zeros_like(command_y_yaw)
            )
        reward *= command_factor
        reward[self.stair_idx] *= 0.2
        return reward
    
    def _reward_power_dist(self):
        power = self.torques*self.dof_vel
        return torch.var(torch.abs(power),dim=1)
    
    def _reward_stand_dof_vel(self):                                                       
        dof_vel = torch.sum(torch.square(self.dof_vel), dim=1)
        zero_command_ids = torch.logical_and(
            torch.norm(self.commands[:, :2], dim=1) <= self.cfg.commands.stand_com_threshold,
            torch.abs(self.commands[:, 2]) <= self.cfg.commands.stand_com_threshold
        )
        rew = torch.where(zero_command_ids,                                                
                          dof_vel,
                          torch.zeros_like(dof_vel))
        return rew
    
    def _reward_dof_pos_symmetry(self):
        fl_dof_index = [1,2]
        rr_dof_index = [10,11]
        fr_dof_index = [4,5]
        rl_dof_index = [7,8]
        fl_rr_dof_error = self.dof_pos[:,fl_dof_index] - self.dof_pos[:,rr_dof_index]
        fr_rl_dof_error = self.dof_pos[:,fr_dof_index] - self.dof_pos[:,rl_dof_index]
        dof_error = torch.cat((fl_rr_dof_error,fr_rl_dof_error),dim=-1)
        dof_error[self.noflat_idx] *= 0
        fast_command = self.commands[:,0].abs() > 1.5
        dof_error[fast_command] *= 0
        rew = torch.exp(-torch.sum(torch.square(dof_error),dim=-1)*2)
        return rew
    
# ======================================== New reward function ================================ #
    #def Gaussian kernel function
    def G_alpha_sigma_torch(self, x, alpha=1, sigma=1):
        return alpha * torch.exp(-(x / sigma)**2)

    # def generalized Cauchy kernel function
    def C_alpha_beta_sigma_torch(self, x, alpha=1, beta=1, sigma=1):
        return alpha * ((x / sigma)**(2 * beta) + 1)**-1
    
    # 正态分布累积分布函数
    def standard_normal_cdf(self, x, std):
        return 0.5 * (1 + torch.erf(x / (std * torch.sqrt(torch.tensor(2.0)).to(x.device))))
    
    """
    用于计算phase步态，判断当前行进中的agent哪只脚落地
    cdes代表agent对应的四条腿，值为1时抬腿，为0时落地
    0~1以为着空中不在最高点时的摆动
    """
    def get_Cdes(self):
        sigma = 0.02
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        cdes = self.standard_normal_cdf(self.phase_bar, sigma) * (1 - self.standard_normal_cdf(self.phase_bar - 0.5, sigma)) \
            + self.standard_normal_cdf(self.phase_bar - 1, sigma) * (1 - self.standard_normal_cdf(self.phase_bar - 1.5, sigma))
        self.cdes = torch.where(stand_command.unsqueeze(1),
                                torch.zeros_like(cdes),
                                cdes)
        
    def _reward_feet_height_tracking(self):
        a = [0.0, 0.1, 5.0, -18.8, 12.0, 9.6]
        ref_feet_height = sum(a[k] * self.phase_bar**k for k in range(6)) * self.cfg.rewards.max_feet_height_scale  # max_foot_height 10cm
        ref_feet_height *= (self.phase_bar <= 0.5)
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        ref_feet_height *= ~stand_command.unsqueeze(1)

        # Compute feet height
        ground_height = self.terrain_heights_around_feet[:, self.feet_height_idx]
        feet_height = self.rigid_body_state[:, self.feet_indices, 2] - self.cfg.rewards.foot_radius - ground_height
        error = torch.mean(torch.abs(feet_height - ref_feet_height), dim=1)

        # For agent on stairs, reduce the penalty for feet height tracking
        error[self.noflat_idx] *= 0
        fast_command = (torch.norm(self.commands[:, :3], dim=1) > 1.5)
        error[fast_command] *= 0

        r_foot_height = self.C_alpha_beta_sigma_torch(error,1,1,0.02)  # 1/((5 * error) ** 2 + 1) 
        
        
        return r_foot_height
    
    def _reward_feet_height_tracking_sin(self):
        # 分段函数：0-0.25 快速上升，0.25-0.5 缓慢下降
        # 0-0.25: 使用 sin 函数快速上升到最大值
        # 0.25-0.5: 使用更缓慢的下降函数
        # phase_normalized = self.phase_bar * 2  # 将 0-0.5 映射到 0-1
        
        # # 抬腿阶段 (0-0.25): 快速上升，使用 sin 函数
        # lift_phase = (phase_normalized <= 0.5)
        # lift_height = torch.sin(phase_normalized * torch.pi) * lift_phase
        
        # # 落脚阶段 (0.25-0.5): 非常缓慢下降
        # # 将 0.25-0.5 映射到 0-1，然后使用平滑的下降函数
        # touch_phase = (phase_normalized > 0.5) & (phase_normalized <= 1.0)
        # # 计算 touch_phase_normalized，对于非 touch_phase 的情况设为 1.0（避免负数）
        # touch_phase_normalized = torch.where(
        #     touch_phase,
        #     (phase_normalized - 0.5) * 2,  # 0.5-1.0 -> 0-1
        #     torch.ones_like(phase_normalized)  # 非 touch_phase 时设为 1.0
        # )
        # # 使用 clamp 确保值在有效范围内，避免NaN
        # touch_phase_normalized = torch.clamp(touch_phase_normalized, min=1e-8, max=1.0)
        # # 使用 x^0.3 实现非常缓慢的下降，指数越小下降越慢
        # # 在 x=0 时为 1.0，在 x=1 时为 0.0
        # touch_height_val = 1.0 - torch.pow(touch_phase_normalized, 0.3)
        # # 只在 touch_phase 为 True 时使用计算值，否则为 0
        # touch_height = torch.where(touch_phase, touch_height_val, torch.zeros_like(phase_normalized))
        
        # # 合并两个阶段的高度
        # ref_feet_height = (lift_height + touch_height) * self.cfg.rewards.max_feet_height_scale
        # ref_feet_height *= (self.phase_bar <= 0.5)
        
        # stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        # ref_feet_height *= ~stand_command.unsqueeze(1)
        # ground_height = self.terrain_heights_around_feet[:, self.feet_height_idx]
        # feet_height = self.rigid_body_state[:, self.feet_indices, 2] - self.cfg.rewards.foot_radius - ground_height
        # error = torch.sum(torch.abs(feet_height - ref_feet_height), dim=1)
        # fast_command = (torch.norm(self.commands[:, :3], dim=1) > 1.5)

        # r_foot_height = torch.exp(-error**2 * 5)
        # r_foot_height[fast_command] *= 0
        # r_foot_height[self.stair_idx] *= 0.5
        ref_feet_height = torch.sin(self.phase_bar * 2 * torch.pi) * self.cfg.rewards.max_feet_height_scale
        ref_feet_height *= (self.phase_bar <= 0.5)
        
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        ref_feet_height *= ~stand_command.unsqueeze(1)
        ground_height = self.terrain_heights_around_feet[:, self.feet_height_idx]
        feet_height = self.rigid_body_state[:, self.feet_indices, 2] - self.cfg.rewards.foot_radius - ground_height
        error = torch.sum(torch.abs(feet_height - ref_feet_height), dim=1)
        fast_command = (torch.norm(self.commands[:, :3], dim=1) > 1.5)

        r_foot_height = torch.exp(-error**2 * 5)
        r_foot_height[fast_command] *= 0
        r_foot_height[self.noflat_idx] *= 0.
        # r_foot_height[self.stairsdown_idx] *= 0.
        
        return r_foot_height

    def _reward_feet_vel_tracking(self):
        a = [0.0, 0.1, 5.0, -18.8, 12.0, 9.6]
        ref_feet_vel = sum((k+1) * a[k+1] * self.phase_bar**k for k in range(5)) * self.cfg.rewards.max_feet_height_scale   # lift_off: 0.1m/s   touch_down: 0 m/s
        ref_feet_vel *= (self.phase_bar <= 0.5)
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        ref_feet_vel *= ~stand_command.unsqueeze(1)

        feet_vel = self.rigid_body_state[:, self.feet_indices, 9]
        error = torch.sum(feet_vel - ref_feet_vel,dim=1)

        # For agent on stairs, reduce the penalty for feet z_vel tracking
        error[self.stair_idx] /= 2

        r_foot_vel = self.C_alpha_beta_sigma_torch(error,1,1,0.1)
        return r_foot_vel

    # encourage no feet vel when it not swing
    def _reward_phase_vel(self):
        foot_vel_xy_norm = torch.norm(self.rigid_body_state[:, self.feet_indices, 7:10], p=2, dim=-1)
        vel = torch.sum((1-self.cdes) * foot_vel_xy_norm, dim=1)
        r_novel = self.C_alpha_beta_sigma_torch(vel,1,1,0.8)  # ((vel/0.8)**2+1) ** -1
        r_novel[self.noflat_idx] *= 0
        return r_novel
    
    def _reward_phase_vel_flat(self):
        foot_vel_xy_norm = torch.norm(self.rigid_body_state[:, self.feet_indices, 7:9], p=2, dim=-1)
        vel = torch.sum((1-self.cdes) * foot_vel_xy_norm, dim=1)
        r_novel = self.C_alpha_beta_sigma_torch(vel,1,1,0.6)  # ((vel/0.8)**2+1) ** -1
        r_novel[self.noflat_idx] *= 0
        k = self.num_envs / len(self.rough_flat_idx)
        r_novel *= k
        return r_novel
    
    # encourage no base acc when agent stand
    def _reward_phase_stand_base_acc(self):
        last_base_lin_vel = self.last_root_vel[:,:3]
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        base_acc = torch.square(self.base_lin_vel - last_base_lin_vel).sum(dim=1)
        base_acc *= stand_command
        r_noacc = self.C_alpha_beta_sigma_torch(base_acc,1,1,0.1)  # ((base_acc/0.1)**2+1) ** -1
        return r_noacc
    
    # encourage feet contact ground when it not swing
    def _reward_phase_force(self):
        cont_force_norm = torch.norm(self.contact_forces[:,self.feet_indices,:], p=2, dim=-1)
        force = torch.sum(self.cdes * cont_force_norm,dim=1)
        r_noforce = self.C_alpha_beta_sigma_torch(force,1,1,8) # ((force/8)**2 + 1) ** -1
        r_noforce[self.noflat_idx] *= 0
        return r_noforce
    
    def _reward_phase_force_flat(self):
        cont_force_norm = torch.norm(self.contact_forces[:,self.feet_indices,:], p=2, dim=-1)
        force = torch.sum(self.cdes * cont_force_norm,dim=1)
        r_noforce = self.C_alpha_beta_sigma_torch(force,1,1,8) # ((force/8)**2 + 1) ** -1
        r_noforce[self.noflat_idx] *= 0
        k = self.num_envs / len(self.rough_flat_idx)
        r_noforce *= k
        return r_noforce
    
    def _reward_tracking_ref_dof_pos(self):
        """
        Calculates the reward based on the difference between the current joint positions and the target joint positions.
        """
        joint_pos = self.dof_pos.clone()
        pos_target = self.ref_dof_pos.clone()
        diff = joint_pos - pos_target
        error = torch.norm(diff, dim=1)
        fast_command = (torch.norm(self.commands[:, :3], dim=1) > 1.5)
        r = torch.exp(-error**2 * 5)
        # r = torch.exp(-error) - 0.1 * error.clamp(0, 0.5)
        r[self.noflat_idx] *= 0.0
        r[fast_command] *= 0
        return r
    
    def _reward_feet_contact_number(self):
        stand_mask = self.cdes < 0.2
        contact_mask = self.contact_forces[:,self.feet_indices,2] > 50
        match_sc = stand_mask == contact_mask
        reward = torch.where(match_sc, 1, -0.5)
        reward[self.stair_idx] *= 0.
        # reward[self.stair_idx] *=0.
        return torch.mean(reward, dim=1)
    
    def _reward_feet_contact(self):
        # Penalize feet not contacting ground when robot should be standing still
        stand_mask = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold).unsqueeze(1).float()  # shape: (num_envs, 1)
        contact_mask = self.contact_forces[:,self.feet_indices,2] > 5  # shape: (num_envs, num_feet)
        reward = stand_mask * (~contact_mask).float()  # shape: (num_envs, num_feet)
        return torch.mean(reward, dim=1)  # shape: (num_envs,)

    def _reward_stand_still(self):
        # Penalize motion at zero commands
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        error = torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=1)
        r = torch.exp(-error) - 0.4*error - torch.norm(self.dof_vel,dim=1) * 0.01
        r = torch.where(stand_command, r.clone(),
                        torch.zeros_like(r))
        return r
    
    def _reward_stand_still_him(self):
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        dof_err = self.dof_pos - self.default_dof_pos
        return torch.sum(torch.abs(dof_err), dim=1) * stand_command

    def _reward_stand_vel(self):
        # penalize base vel and dof vel when there is no feet vel 
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        base_vel = torch.abs(self.base_lin_vel[:, 0]) + torch.abs(self.base_lin_vel[:, 1]) + torch.abs(self.base_ang_vel[:, 2])
        no_foot_vel = (torch.norm(self.rigid_body_state[:, self.feet_indices, 7:9], p=2, dim=-1) <= self.cfg.commands.stand_com_threshold)
        no_foot_vel = torch.all(no_foot_vel == False, dim=1)
        r = base_vel * no_foot_vel

        r = torch.where(stand_command, 
                        r.clone(),
                        torch.zeros_like(r))
        
        return r

    def _reward_base_lin_acc(self):
        last_base_lin_vel = self.last_base_lin_vel
        reward = torch.square(self.base_lin_vel - last_base_lin_vel).sum(dim=1)
        return reward
    
    def _reward_base_ang_acc(self):
        last_base_ang_vel = self.last_base_ang_vel[:,:2]
        reward = torch.square(self.base_ang_vel[:,:2] - last_base_ang_vel).sum(dim=1)
        # reward[self.noflat_idx] *= 0.3
        return reward
    
    def _reward_default_joint_pos(self):
        """
        Calculates the reward for keeping joint positions close to default positions, with a focus 
        on penalizing deviation in yaw and roll directions. Excludes yaw and roll from the main penalty.
        """
        joint_diff = self.dof_pos - self.default_dof_pos
        error = torch.abs(joint_diff).sum(dim=1)
        sigma_based_vel = 0.2
        stand_flag = torch.norm(self.commands, dim=1,keepdim=True) <= self.cfg.commands.stand_com_threshold
        commands = torch.where(stand_flag,
                               torch.zeros_like(self.commands),
                               self.commands
                                )
        commands = torch.sum(commands[:, :3], dim=1)
        sigma_based_vel *= torch.clamp(commands - 1, min=1)
        r = self.C_alpha_beta_sigma_torch(error, alpha=1, beta=1, sigma=sigma_based_vel)   # 1/（（error/base_vel）**2 + 1）
        r[self.noflat_idx] *= 0.3
        return r
    
    def _reward_default_hip_yaw_roll_pos(self):
        """
        Calculates the reward for keeping joint positions close to default positions, with a focus 
        on penalizing deviation in yaw and roll directions. Excludes yaw and roll from the main penalty.
        """
        joint_diff = self.dof_pos - self.default_dof_pos
        hip_yaw_roll = joint_diff[:, self.cfg.asset.hip_idx]
        error = torch.abs(hip_yaw_roll).sum(dim=1)
        error = torch.clamp(error, 0, 50)
        r = 1 / (error + 0.2)
        r[self.stair_idx] *= 0
        return r
    
    def _reward_feet_distance(self):
        F_feet_dist = torch.norm(self.rigid_body_state[:,self.feet_indices[0],:2] - self.rigid_body_state[:,self.feet_indices[1],:2],dim=1)
        H_feet_dist = torch.norm(self.rigid_body_state[:,self.feet_indices[2],:2] - self.rigid_body_state[:,self.feet_indices[3],:2],dim=1)
        min_fd = self.cfg.rewards.min_dist
        max_fd = self.cfg.rewards.max_dist
        d_min = torch.clamp(F_feet_dist - min_fd, -0.2, 0.) + torch.clamp(H_feet_dist - min_fd, -0.2, 0.)
        d_max = torch.clamp(F_feet_dist - max_fd, 0, 0.2) + torch.clamp(H_feet_dist - max_fd, 0, 0.2)
        return (torch.exp(-torch.abs(d_min) * 100) + torch.exp(-torch.abs(d_max) * 100)) / 2
    
    def _reward_feet_pos_x(self):
        feet_pos_to_base_gl = self.rigid_body_state[:,self.feet_indices,:3] - self.root_states[:,None,:3]
        base_quat_expand = self.base_quat.unsqueeze(1).expand(-1, self.num_feet, -1).reshape(-1,4)
        feet_pos_to_base_expand = quat_rotate_inverse(base_quat_expand, feet_pos_to_base_gl.reshape(-1, 3))
        feet_pos_to_base = feet_pos_to_base_expand.reshape(self.num_envs,-1,3)
        feet_pos_x = feet_pos_to_base[:,:,0].abs() - self.cfg.init_state.default_feet_pos[0][0]
        error_1 = torch.norm(feet_pos_x,dim=-1)
        # error_2 = torch.norm(feet_pos_x[:,[0,2]] + feet_pos_x[:,[1,3]],dim=-1)
        rew = self.C_alpha_beta_sigma_torch(error_1, 1, 10, 0.5)
        return rew
        
    def _reward_feet_pos_y(self):
        feet_pos_to_base_gl = self.rigid_body_state[:,self.feet_indices,:3] - self.root_states[:,None,:3]
        base_quat_expand = self.base_quat.unsqueeze(1).expand(-1, self.num_feet, -1).reshape(-1,4)
        feet_pos_to_base_expand = quat_rotate_inverse(base_quat_expand, feet_pos_to_base_gl.reshape(-1, 3))
        feet_pos_to_base = feet_pos_to_base_expand.reshape(self.num_envs,-1,3)
        feet_pos_y = feet_pos_to_base[:,:,1] - torch.tensor(self.cfg.init_state.default_feet_pos,device=self.device).unsqueeze(0)[:,:,1]
        error_1 = torch.norm(feet_pos_y,dim=-1)
        weight = 1 / (torch.abs(self.base_lin_vel[:,1])*10 + 1)
        error_1 *= weight
        rew = self.C_alpha_beta_sigma_torch(error_1, 1, 1, 0.03)
        return rew
    
    def _reward_feet_pos_z(self):
        feet_pos_to_base_gl = self.rigid_body_state[:,self.feet_indices,:3] - self.root_states[:,None,:3]
        base_quat_expand = self.base_quat.unsqueeze(1).expand(-1, self.num_feet, -1).reshape(-1,4)
        feet_pos_to_base_expand = quat_rotate_inverse(base_quat_expand, feet_pos_to_base_gl.reshape(-1, 3))
        feet_pos_to_base = feet_pos_to_base_expand.reshape(self.num_envs,-1,3)
        feet_pos_z = feet_pos_to_base[:,:,2] - self.cfg.init_state.default_feet_pos[0][2]
        feet_contact = self.contact_forces[:,self.feet_indices,2] > 10
        error_1 = torch.norm(feet_pos_z * feet_contact,dim=-1)
        error_1[self.stair_idx] *= 0.4
        rew = self.C_alpha_beta_sigma_torch(error_1, 1, 1, 0.03)
        rew_stair = self.C_alpha_beta_sigma_torch(error_1, 1, 1, 0.03)
        rew[self.stair_idx] = rew_stair[self.stair_idx]
        return rew
    
    def _reward_stand_feet_pos(self):
        feet_pos_to_base_gl = self.rigid_body_state[:,self.feet_indices,:3] - self.root_states[:,None,:3]
        base_quat_expand = self.base_quat.unsqueeze(1).expand(-1, self.num_feet, -1).reshape(-1,4)
        feet_pos_to_base_expand = quat_rotate_inverse(base_quat_expand, feet_pos_to_base_gl.reshape(-1, 3))
        feet_pos_to_base = feet_pos_to_base_expand.reshape(self.num_envs,-1,3)
        feet_pos_2_default = feet_pos_to_base - torch.tensor(self.cfg.init_state.default_feet_pos,device=self.device).unsqueeze(0)
        error_xy = torch.norm(feet_pos_2_default[:,:,:2],dim=-1).mean(dim=-1)
        error_z = torch.mean(feet_pos_2_default[:,:,2],dim=-1)
        error_z[self.stair_idx] *= 0.5
        rew_xy = self.C_alpha_beta_sigma_torch(error_xy, 1, 1, 0.03)
        rew_z = self.C_alpha_beta_sigma_torch(error_z, 1, 1, 0.02)
        rew_xyz = rew_xy + rew_z
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        rew = torch.where(stand_command,
                          rew_xyz,
                          torch.zeros_like(rew_xyz))
        
        return rew
    
    
    def _reward_feet_contact_velocity(self):
        # Penalize feet velocity when in contact (using body frame velocity)
        feet_contact = self.contact_forces[:, self.feet_indices, 2] > 0.5  
        # last_feet_vel is already in body frame, shape: (num_envs, num_feet, 3)
        feet_vel_z = torch.clamp(self.last_feet_vel[:,:,2], max=0.0)
        feet_velocity = torch.norm(self.last_feet_vel, dim=-1)
        reward = torch.sum(torch.square(feet_vel_z) * feet_contact, dim=1)  
        reward[self.stair_idx] *= 2
        return reward
    
    def _reward_feet_contact_velocity_z(self):
        feet_contact = (self.contact_forces[:, self.feet_indices, 2] > 5.0).float()
        feet_velocity_z = torch.abs(self.rigid_body_state[:, self.feet_indices, 9])
        reward = torch.sum(torch.square(feet_velocity_z) * feet_contact, dim=1)
        reward[self.stair_idx] *= 2
        return reward
        
    def _reward_feet_contact_forces_max(self):
        # penalize high contact forces
        reward = torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  600).clip(min=0.), dim=1)    
        return reward 
    
    def _reward_feet_contact_forces_sensor(self):
        # penalize high contact forces
        reward = torch.sum((torch.norm(self.sensor_forces[:,:], dim=-1) -  80).clip(min=0.), dim=1)    
        return reward 
    
    
    def _reward_contact_no_vel(self):
        # Penalize contact with no velocity
        feet_velocity = torch.norm(self.rigid_body_state[:, self.feet_indices, 7:10], dim=-1)
        contact = torch.norm(self.contact_forces[:, self.feet_indices, :3], dim=2) > 1.
        contact_feet_vel = feet_velocity * contact
        penalize = torch.square(contact_feet_vel)
        return torch.sum(penalize, dim=1)
    
    def _reward_feet_slip(self):
        """
        Calculates the reward for minimizing foot slip. The reward is based on the contact forces 
        and the speed of the feet. A contact threshold is used to determine if the foot is in contact 
        with the ground. The speed of the foot is calculated and scaled by the contact condition.
        """
        contact = self.contact_forces[:, self.feet_indices, 2] > 5.
        foot_speed_norm = torch.norm(self.rigid_body_state[:, self.feet_indices, 7:9], dim=2)
        rew = torch.square(foot_speed_norm)
        rew *= contact
        return torch.sum(rew, dim=1)   
    
    def _reward_tracking_heading_direction(self):
        forward = quat_apply(self.base_quat, self.forward_vec)
        heading = torch.atan2(forward[self.noflat_idx, 1], forward[self.noflat_idx, 0])
        error = wrap_to_pi(self.commands[self.noflat_idx, 3] - heading)
        rew = torch.zeros(self.num_envs,device=self.device)
        k = self.num_envs / (len(self.noflat_idx) + 1)
        rew[self.noflat_idx] = torch.exp(- 2* error.abs()) * k
        return rew
    
    def _reward_hip_pos_limits(self):
        # Penalize hip dof pos too far from default value
        hip_pos = self.dof_pos[:,[0,3,6,9]]
        reward = torch.sum(torch.square(hip_pos - self.default_dof_pos[:,[0,3,6,9]]),dim=1)

        command_y_yaw = torch.abs(self.commands[:, 1]) + torch.abs(self.commands[:, 2])

        command_factor = torch.where(
                command_y_yaw <= 3.0,
                1.0 / (1.0 + command_y_yaw * 2),
                torch.zeros_like(command_y_yaw)
            )
        reward *= command_factor
        reward[self.stair_idx] *= 0.5
        return reward

    def _reward_base_uprightness(self):
        reward = torch.square(1 - self.projected_gravity[:, 2])
        reward[self.stair_idx] *= 0.
        return reward
    
    
    def _reward_feet_contact_forces_y(self):
        # penalize high contact forces in y-axis
        return torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, 1:2], dim=-1) -  self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)

    def _reward_feet_contact_forces_symmetry(self):
        # penalize differences in contact forces between diagonal feet pairs
        cont_force_norm = torch.norm(self.contact_forces[:,self.feet_indices,:], p=2, dim=-1)
        fl_rr_diff = torch.abs(cont_force_norm[:, 0] - cont_force_norm[:, 3])
        fr_rl_diff = torch.abs(cont_force_norm[:, 1] - cont_force_norm[:, 2])
        symmetry_penalty = fl_rr_diff + fr_rl_diff
        symmetry_penalty[self.noflat_idx] *= 0.1
        return symmetry_penalty 
    def _reward_calf_forces_symmetry(self):
        # penalize differences in contact forces between diagonal feet pairs
        fl_rr_diff = torch.abs(self.torques[:, 2] - self.torques[:, 11])
        fr_rl_diff = torch.abs(self.torques[:, 5] - self.torques[:, 8])
        symmetry_penalty = fl_rr_diff + fr_rl_diff
        symmetry_penalty[self.noflat_idx] *= 0.1
        return symmetry_penalty 
    
    def _reward_feet_vel(self):
        feet_vel = torch.clamp(self.last_feet_vel[:,:,2], max=0.0)
        r = torch.sum(torch.square(feet_vel), dim=1)
        return r
    
    def _reward_dof_vel_smoothness(self):
        """
        Encourages smoothness in the robot's actions by penalizing large differences between consecutive actions.
        This is important for achieving fluid motion and reducing mechanical stress.
        """
        return torch.sum(torch.square(self.dof_vel + self.last_last_dof_vel - 2 * self.last_dof_vel), dim=1)
    
    def _reward_feet_vel_phase(self):
        ref_feet_height = torch.sin(self.phase_bar * 2 * torch.pi) * self.cfg.rewards.max_feet_height_scale
        ref_feet_height *= (self.phase_bar <= 0.5)
        
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        ref_feet_height *= ~stand_command.unsqueeze(1)
        
        feet_velocity = self.rigid_body_state[:, self.feet_indices, 9]
        reward = torch.sum(feet_velocity *(ref_feet_height<0.02), dim=1)
        return reward
    
    def _reward_feet_acc(self):
        # Get z-velocity for all feet in world frame: shape (num_envs, num_feet)
        feet_lin_vel_world = self.rigid_body_state[:,self.feet_indices,7:10]  # shape: (num_envs, num_feet, 3) - world frame
        feet_lin_vel_z_world = feet_lin_vel_world[:,:,2]  # shape: (num_envs, num_feet) - world frame z-velocity
        # Get previous z-velocity in world frame (need to convert from body frame)
        # For z-velocity, we can approximate by using current world z-vel minus base z-vel change
        # Or we can store last world frame z-vel separately. For now, use body frame z-vel as approximation
        # Note: body frame z-vel is similar to world frame z-vel when robot is upright
        feet_vel_z_body = self.last_feet_vel[:,:,2]  # body frame z-velocity
        # Approximate world z-vel from body z-vel (this is approximate, exact conversion would need base orientation)
        feet_acc = (feet_lin_vel_z_world - feet_vel_z_body) / self.dt
        rew = torch.sum(torch.abs(feet_acc)*(feet_lin_vel_z_world<0.0).float(), dim=1)
        # rew[self.stair_idx] *= 2
        return rew
    
    def _reward_feet_acc_z(self):
        # Get z-velocity in world frame
        feet_lin_vel_world = self.rigid_body_state[:,self.feet_indices,7:10]
        feet_lin_vel_z_world = feet_lin_vel_world[:,:,2]
        # Use body frame z-vel as approximation (see comment in _reward_feet_acc)
        feet_vel_z_body = self.last_feet_vel[:,:,2]
        feet_acc_z = (feet_lin_vel_z_world - feet_vel_z_body) / self.dt
        rew = torch.sum(torch.abs(feet_acc_z), dim=1)
        # rew[self.stair_idx] *= 2
        return rew
    
    def _reward_feet_contact_forces_vel(self):
        # penalize high contact forces
        feet_lin_vel_z = self.rigid_body_state[:,self.feet_indices,9].clip(max=0.0)
        feet_contact_forces_z = self.contact_forces[:, self.feet_indices, 2] * feet_lin_vel_z
        reward = torch.sum(torch.abs(feet_contact_forces_z).clip(min=0.), dim=1)    
        return reward
    
    def _reward_feet_contact_forces_z(self):
        # penalize high contact forces in y-axis
        return torch.sum((self.contact_forces[:, self.feet_indices, 2] -  self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)

    def _reward_feet_contact_forces_square(self):
        # penalize high contact forces
        reward = torch.sum((torch.square(self.contact_forces[:, self.feet_indices, :]) -  self.cfg.rewards.max_contact_force).clip(min=0.), dim=(1, 2))    
        return reward 
    
    def _reward_root_vel_acc_z(self):
        # Penalize falling from height (downward acceleration)
        root_vel_z = self.root_states[:, 9]  
        last_root_vel_z = self.last_root_vel[:, 2]  
        acc_z = (root_vel_z - last_root_vel_z) / self.dt
        downward_acc = acc_z.clip(max=0.0) 
        reward = torch.square(downward_acc)
        return reward