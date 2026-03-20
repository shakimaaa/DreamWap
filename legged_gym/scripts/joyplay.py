import cv2
import re
import time
import pygame
from legged_gym.envs import *
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base import observation_buffer
from legged_gym.utils import  get_args, export_policy_as_jit, task_registry, Logger
from datetime import datetime
from isaacgym import gymtorch
from isaacgym.torch_utils import *
from threading import Thread
import torch

x_vel_cmd, y_vel_cmd, yaw_vel_cmd = 0., 0.0, 0.0
# x_scale, y_scale, yaw_scale = 2.5, 2.0, 0.0
joystick_use = True
joystick_opened = False
global reset_pos
global flash

if joystick_use:
    pygame.init()
    try:
        joystick = pygame.joystick.Joystick(0)
        joystick.init()
        joystick_opened = True
        print("[手柄] 已连接，按键说明：")
        print("  左摇杆：前后/左右 → 前进后退/平移")
        print("  右摇杆左右 → 转向")
        print("  X键 → 切换相机(跟随/自由)")
        print("  A键 → 原地复位  B键 → 向前闪现")
    except Exception as e:
        print(f"无法打开手柄：{e}")

    exit_flag = False

    def handle_joystick_input():
        global exit_flag, x_vel_cmd, y_vel_cmd, yaw_vel_cmd, CAMERA_MODE, reset_pos, flash

        X_button_was_pressed = False     # 是否聚焦于机器人
        A_button_was_pressed = False     # 原地复位
        B_button_was_pressed = False     # 闪现
           
        while not exit_flag:
            # 获取手柄输入
            pygame.event.get()
            
            X_button_pressed = joystick.get_button(2)
            A_button_pressed = joystick.get_button(0)
            B_button_pressed = joystick.get_button(1)

            if X_button_pressed and not X_button_was_pressed:
                CAMERA_MODE = "follow" if CAMERA_MODE == "free" else "free"
                print(f"Camera mode switched to:{CAMERA_MODE}")
            X_button_was_pressed = X_button_pressed

            if A_button_pressed and not A_button_was_pressed:
                reset_pos = True
                print("press A")
            A_button_was_pressed = A_button_pressed
            
            if B_button_pressed and not B_button_was_pressed:
                flash = True
                print("press B")
            B_button_was_pressed = B_button_pressed
            
            # 更新机器人命令
            x_vel_cmd = -joystick.get_axis(1) * 1
            y_vel_cmd = -joystick.get_axis(0) * 0.65
            yaw_vel_cmd = -joystick.get_axis(3) * 0.8

            # print(x_vel_cmd, y_vel_cmd, yaw_vel_cmd)

            pygame.time.delay(100)

    if joystick_opened and joystick_use:
        joystick_thread = Thread(target=handle_joystick_input)
        joystick_thread.start()


def play(args):
    global reset_pos, flash
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # override some parameters for testing
    env_cfg.env.num_envs = 1
    env_cfg.init_state.rand_xy_range = 1.0
    env_cfg.env.episode_length_s = 10000    #modify to change the running time 
    # env_cfg.terrain.num_rows = 2
    # env_cfg.terrain.num_cols = 2   #20
    # env_cfg.terrain.terrain_proportions = [0.2, 0.2, 0.2, 0.2, 0.2]
    env_cfg.terrain.curriculum = True
    env_cfg.terrain.debug_viz = False
    env_cfg.noise.add_noise = True    #True
    # env_cfg.domain_rand.randomize_friction = True
    env_cfg.domain_rand.push_robots = False
    # env_cfg.domain_rand.randomize_pd_gains = False#False
    # env_cfg.domain_rand.randomize_base_mass = True  
    # env_cfg.domain_rand.randomize_com = True#False   
    # env_cfg.domain_rand.randomize_torque = False  #
    # env_cfg.domain_rand.randomize_lag_timesteps = True
    # env_cfg.domain_rand.randomize_coulomb_friction = True
    # env_cfg.asset.terminate_after_contacts_on = []
    lin_vel_scale=env_cfg.normalization.obs_scales.lin_vel
    ang_vel_scale=env_cfg.normalization.obs_scales.ang_vel
    env_cfg.commands.heading_command = False
    train_cfg.runner.amp_num_preload_transitions = 1

    # prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    
    # 指定初始位置
    env.terrain_levels = torch.ones(env.num_envs, dtype=int, device=env.device)
    env.terrain_types = torch.ones(env.num_envs, dtype=int, device=env.device)
    _, _, _ = env.reset()

    # load policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)
    
    obs = env.get_observations()
    
    # export policy as a jit module (used to run it from C++)
    current_date_str = datetime.now().strftime('%Y-%m-%d')
    current_time_str = datetime.now().strftime('%H-%M-%S')
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', 
                            train_cfg.runner.experiment_name, 'exported_policies',
                            current_date_str, current_time_str)
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as jit script to: ', path)
    logger = Logger(env.dt)
    np.random.seed(int(time.time())) 
    # robot_index = np.random.randint(0,env_cfg.env.num_envs) # which robot is used for logging
    # print('*******',robot_index)
    joint_index = 2 # which joint is used for logging
    stop_state_log = 30000 # number of steps before plotting states
    stop_rew_log = env.max_episode_length + 1 # number of steps before print average episode rewards
    camera_position = np.array(env_cfg.viewer.pos, dtype=np.float64)
    camera_vel = np.array([1., 1., 0.])
    camera_direction = np.array(env_cfg.viewer.lookat) - np.array(env_cfg.viewer.pos)
    img_idx = 0
    env_ids = torch.arange(env.num_envs, device=env.device)

    robot_index = 0
    joint_index = 1 # which joint is used for logging


    hip_FL_index = 0
    thigh_FL_index = 1
    calf_FL_index = 2
    hip_FR_index = 3
    thigh_FR_index = 4
    calf_FR_index = 5
    hip_RL_index = 6
    thigh_RL_index = 7
    calf_RL_index = 8
    hip_RR_index = 9
    thigh_RR_index = 10
    calf_RR_index = 11


    if env.actor_obs_hist_steps != None:
        obs_buf_history = observation_buffer.ObservationBuffer(
        env.num_envs, env.num_proprio_obs,
        env.actor_obs_hist_steps, env.device)
    
    # if 'phase' in train_cfg.runner.experiment_name:
    #     obs[:,-5:-2]=torch.tensor([x_vel_cmd*lin_vel_scale, y_vel_cmd*lin_vel_scale, yaw_vel_cmd*ang_vel_scale])
    # else:
    #     obs[:,-3:]=torch.tensor([x_vel_cmd*lin_vel_scale, y_vel_cmd*lin_vel_scale, yaw_vel_cmd*ang_vel_scale])
    obs_buf_history.insert(obs[:,-env_cfg.env.num_proprio_obs:])
    actor_obs = obs_buf_history.get_obs_vec(np.arange(env.actor_obs_hist_steps))
    try:
        # for i in range(10*int(env.max_episode_length)):
        for i in range(10*int(env.max_episode_length)):
            with torch.no_grad():
                actions = policy(actor_obs.detach())
                env.commands[:, :3] = torch.tensor([x_vel_cmd, y_vel_cmd, yaw_vel_cmd])
                obs, privileged_obs,terrain_obs, rews, dones, infos, _ = env.step(actions.detach())
                
                obs_buf_history.insert(obs[:,-env_cfg.env.num_proprio_obs:])
                actor_obs = obs_buf_history.get_obs_vec(np.arange(env.actor_obs_hist_steps))
                
                if RECORD_FRAMES:
                    if i % 2:
                        filename = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'frames', f"{img_idx}.png")
                        env.gym.write_viewer_image_to_file(env.viewer, filename)
                        img_idx += 1 

                print(  "x命令：", round(float(x_vel_cmd), 5),
                        "x速度：", round(float(env.base_lin_vel[0][0]), 5),
                        "y命令：", round(float(y_vel_cmd), 5), 
                        "y速度：", round(float(env.base_lin_vel[0][1]), 5),
                        "yaw命令:", round(float(yaw_vel_cmd), 5), 
                        "yaw速度:", round(float(env.base_ang_vel[0][2]), 5),
                        "身高:", round(float(env.root_states[:, 2] - torch.mean(env.terrain_heights_around_root, dim=1)), 5) )
                # print("contact_forces:",env.contact_forces[:, env.feet_indices, 2])
                wheel_idx = [3,7,11,15]
                # print("dof_vel:",env.dof_vel[:,wheel_idx])
                # print("torques:",env.torques[:,wheel_idx])
                # print("actions:",actions[:,wheel_idx])

                if CAMERA_MODE == "follow":
                    # camera_position += camera_vel * env.dt
                    # env.set_camera(camera_position, camera_position + camera_direction)
                    look_at = np.array(env.root_states[0, :3].cpu(), dtype=np.float64)
                    # camera_rot = (camera_rot + camera_rot_per_sec * env.dt) % (2 * np.pi)
                    yaw = env.quaternion_to_euler(env.root_states[:, 3:7])[:,2]
                    camera_rot = yaw.squeeze(0).cpu().numpy() + np.pi
                    camera_relative_position = 2.0 * np.array(
                            [np.cos(camera_rot), np.sin(camera_rot), 0.45])
                    env.set_camera(look_at + camera_relative_position, look_at)

                if reset_pos == True:    
                    last_root_states =  env.root_states.clone( )  
                    env.root_states[:,:] = env.base_init_state
                    env.root_states[:, :2] += last_root_states[:,:2]
                    env.root_states[:, 2:3] += last_root_states[:,2:3] + 0.3
                    env_ids_int32 = env_ids.to(dtype=torch.int32)
                    env.gym.set_actor_root_state_tensor_indexed(
                            env.sim, gymtorch.unwrap_tensor(env.root_states),
                            gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
                    
                    env.dof_pos[:] = env.default_dof_pos 
                    env.dof_vel[:] = 0.

                    env_ids_int32 = env_ids.to(dtype=torch.int32)
                    env.gym.set_dof_state_tensor_indexed(env.sim,
                                              gymtorch.unwrap_tensor(env.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
                    print("reset_pos:",reset_pos)
                    reset_pos = False
                    
                if flash == True:    
                    length = 6.0
                    forward = quat_apply(env.base_quat, env.forward_vec) 
                    dxy = length * forward[:,:2] / torch.norm(forward, dim=1)
                    # env.root_states[:,:] = env.base_init_state
                    env.root_states[:, :2] += dxy
                    env.root_states[:, 2:3] = 1.0
                    env_ids_int32 = env_ids.to(dtype=torch.int32)
                    env.gym.set_actor_root_state_tensor_indexed(
                            env.sim, gymtorch.unwrap_tensor(env.root_states),
                            gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
                    
                    env.dof_pos[:] = env.default_dof_pos 
                    env.dof_vel[:] = 0.

                    env_ids_int32 = env_ids.to(dtype=torch.int32)
                    env.gym.set_dof_state_tensor_indexed(env.sim,
                                              gymtorch.unwrap_tensor(env.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
                    print("flash:",flash)
                    flash = False
                    
                if i < stop_state_log:
                    logger.log_states(
                        {
                            #action
                            'action_hip_FL': actions[robot_index, hip_FL_index].item(),
                            'action_thigh_FL': actions[robot_index, thigh_FL_index].item(),
                            'action_calf_FL': actions[robot_index, calf_FL_index].item(),

                            'action_hip_FR': actions[robot_index, hip_FR_index].item(),
                            'action_thigh_FR': actions[robot_index, thigh_FR_index].item(),
                            'action_calf_FR': actions[robot_index, calf_FR_index].item(),

                            'action_hip_RL': actions[robot_index, hip_RL_index].item(),
                            'action_thigh_RL': actions[robot_index, thigh_RL_index].item(),
                            'action_calf_RL': actions[robot_index, calf_RL_index].item() ,

                            'action_hip_RR': actions[robot_index, hip_RR_index].item(),
                            'action_thigh_RR': actions[robot_index, thigh_RR_index].item(),
                            'action_calf_RR': actions[robot_index, calf_RR_index].item(),

                            #torque
                            'dof_torque_hip_FL': env.torques[robot_index, hip_FL_index].item(),
                            'dof_torque_thigh_FL': env.torques[robot_index, thigh_FL_index].item(),
                            'dof_torque_calf_FL': env.torques[robot_index, calf_FL_index].item(),

                            'dof_torque_hip_FR': env.torques[robot_index, hip_FR_index].item(),
                            'dof_torque_thigh_FR': env.torques[robot_index, thigh_FR_index].item(),
                            'dof_torque_calf_FR': env.torques[robot_index, calf_FR_index].item(),

                            'dof_torque_hip_RL': env.torques[robot_index, hip_RL_index].item(),
                            'dof_torque_thigh_RL': env.torques[robot_index, thigh_RL_index].item(),
                            'dof_torque_calf_RL': env.torques[robot_index, calf_RL_index].item(),

                            'dof_torque_hip_RR': env.torques[robot_index, hip_RR_index].item(),
                            'dof_torque_thigh_RR': env.torques[robot_index, thigh_RR_index].item(),
                            'dof_torque_calf_RR': env.torques[robot_index, calf_RR_index].item(),

                            #dof_pos
                            'dof_pos_hip_FL': env.dof_pos[robot_index, hip_FL_index].item(),
                            'dof_pos_thigh_FL': env.dof_pos[robot_index, thigh_FL_index].item(),
                            'dof_pos_calf_FL': env.dof_pos[robot_index, calf_FL_index].item(),
                            
                            'dof_pos_hip_FR': env.dof_pos[robot_index, hip_FR_index].item(),
                            'dof_pos_thigh_FR': env.dof_pos[robot_index, thigh_FR_index].item(),
                            'dof_pos_calf_FR': env.dof_pos[robot_index, calf_FR_index].item(),

                            'dof_pos_hip_RL': env.dof_pos[robot_index, hip_RL_index].item(),
                            'dof_pos_thigh_RL': env.dof_pos[robot_index, thigh_RL_index].item(),
                            'dof_pos_calf_RL': env.dof_pos[robot_index, calf_RL_index].item(),

                            'dof_pos_hip_RR': env.dof_pos[robot_index, hip_RR_index].item(),
                            'dof_pos_thigh_RR': env.dof_pos[robot_index, thigh_RR_index].item(),
                            'dof_pos_calf_RR': env.dof_pos[robot_index, calf_RR_index].item(),

                            #self.vel
                            'dof_vel_hip_FL': env.dof_vel[robot_index, hip_FL_index].item(),
                            'dof_vel_thigh_FL': env.dof_vel[robot_index, thigh_FL_index].item(),
                            'dof_vel_calf_FL': env.dof_vel[robot_index, calf_FL_index].item(),
                            
                            'dof_vel_hip_FR': env.dof_vel[robot_index, hip_FR_index].item(),
                            'dof_vel_thigh_FR': env.dof_vel[robot_index, thigh_FR_index].item(),
                            'dof_vel_calf_FR': env.dof_vel[robot_index, calf_FR_index].item(),

                            'dof_vel_hip_RL': env.dof_vel[robot_index, hip_RL_index].item(),
                            'dof_vel_thigh_RL': env.dof_vel[robot_index, thigh_RL_index].item(),
                            'dof_vel_calf_RL': env.dof_vel[robot_index, calf_RL_index].item(),

                            'dof_vel_hip_RR': env.dof_vel[robot_index, hip_RR_index].item(),
                            'dof_vel_thigh_RR': env.dof_vel[robot_index, thigh_RR_index].item(),
                            'dof_vel_calf_RR': env.dof_vel[robot_index, calf_RR_index].item(),
                        }
                    )
                elif i==stop_state_log:
                    logger.plot_states()
                    print("plotting done!")
                    
                if  0 < i < stop_rew_log:
                    if infos["episode"]:
                        num_episodes = torch.sum(env.reset_buf).item()
                        if num_episodes>0:
                            logger.log_rewards(infos["episode"], num_episodes)
                elif i==stop_rew_log:
                    logger.print_rewards()

    except KeyboardInterrupt:
        # 在接收到 Ctrl+C 时，设置退出标志
        exit_flag = True
        if joystick_opened and joystick_use:
            joystick_thread.join()  # 等待线程退出

if __name__ == '__main__':
    EXPORT_POLICY = False
    RECORD_FRAMES = False
    CAMERA_MODE = "free" # 自由模式/跟随模式状态码
    reset_pos = False
    flash = False
    args = get_args()
    play(args)