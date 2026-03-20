import numpy as np

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class MeasuredPoint:
    # 指定测量点的范围
    measure_heights = True
    measured_points_around_root_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line)
    measured_points_around_root_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
    num_points_around_root = len(measured_points_around_root_x)*len(measured_points_around_root_y)
    measured_points_around_feet_x = [-0.06, -0.03, 0, 0.03, 0.06]
    measured_points_around_feet_y = [-0.06, -0.03, 0, 0.03, 0.06]
    num_points_around_feet = len(measured_points_around_feet_x)*len(measured_points_around_feet_y)*4    #两个脚

class P1Cfg( LeggedRobotCfg ):
    class env( LeggedRobotCfg.env ):
        num_envs = 4096
        actor_obs_hist_steps = 6  # Number of steps of history to include.
        num_observations = 282
        num_proprio_obs = 47
        critic_obs_hist_steps = 1   #critic网络也可以加历史信息
        single_num_privileged_obs = 44 + num_proprio_obs
        num_privileged_obs = single_num_privileged_obs * critic_obs_hist_steps      
        using_terrain_height_around_feet = True
        using_feet_height = True
        using_root_height = True
        single_num_terrain_obs = MeasuredPoint.num_points_around_root       # terrain_heights_around_root + terrain_heights_around_feet + 足端高度feet_height + root_height
        if using_terrain_height_around_feet:
            single_num_terrain_obs += MeasuredPoint.num_points_around_feet
        if using_feet_height:
            single_num_terrain_obs += 4
        if using_root_height:
            single_num_terrain_obs += 1
        num_terrain_obs = single_num_terrain_obs * critic_obs_hist_steps
        
        num_dof = 12
        num_phase_obs = 2
        num_angle_obs = 6
        phase_mirror_index = [0, 1]
        command_mirror_index = [0,1,2]
        dof_mirror_index = [3,4,5,0,1,2,9,10,11,6,7,8]
        angle_mirror_index = [0,1,2,3,4,5]
        command_mirror_index = [0,1,2]
        obs_mirror_index = phase_mirror_index
        num_obs_mirror = len(phase_mirror_index)
        for i in command_mirror_index:
            obs_mirror_index.append(num_obs_mirror +i)
        num_obs_mirror += len(command_mirror_index)
        for i in dof_mirror_index:
            obs_mirror_index.append(num_obs_mirror +i)
        num_obs_mirror += len(dof_mirror_index)
        for i in dof_mirror_index:
            obs_mirror_index.append(num_obs_mirror +i)
        num_obs_mirror += len(dof_mirror_index)
        for i in dof_mirror_index:
            obs_mirror_index.append(num_obs_mirror +i)
        num_obs_mirror += len(dof_mirror_index)
        for i in angle_mirror_index:
            obs_mirror_index.append(num_obs_mirror +i)
        num_obs_mirror += len(angle_mirror_index)  

        phase_mirror_signs = [-1, -1]
        command_mirror_signs = [1,-1,-1]
        dof_mirror_signs = [-1,1,1] * 4
        angle_mirror_signs = [-1,1,-1,1,-1,1]
        obs_mirror_signs = phase_mirror_signs + command_mirror_signs + dof_mirror_signs*3 + angle_mirror_signs
        
        action_mirror_index = dof_mirror_index
        action_mirror_signs = dof_mirror_signs

    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/lr_p1/urdf/lr_p1.urdf'
        foot_name = "foot"
        penalize_contacts_on = ["base", "thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter
        flip_visual_attachments = False
        fix_base_link = False
        
        trunk_link_name = ["base_link"]
        leg_joint_name = ["FL_thigh_joint", "FL_calf_joint", "FL_foot_fixed"] #指定一条腿的就行
        
        robot_para = [0.1168, 0.3000, 0.3100, 0.2*1.4300, 0.2*4.0809, 0.2*0.7139, 0.4600, 0.2600, 0.1800]   # leg_length(3) + leg_mass(3) + trunk_size(3) + trunk_mass（auto calculate in env）
        hip_idx = [0, 3, 6, 9]
        thigh_idx = [1, 4, 7, 10]
        calf_idx = [2, 5, 8, 11]
        dof_vel_limit = [17.5, 17.5, 16.1]
        torque_limit = [84, 84, 150]
        power_limit = [300, 300, 450]
        soft_dof_vel_limit = 0.9
        soft_torque_limit = 0.9
        soft_power_limit = 0.9
        
    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.61]     # x,y,z [m]        #z :0.44
        default_joint_angles = {   # = target angles [rad] when action = 0.0
            "FL_hip_joint": 0.,    # [rad]
            "RL_hip_joint": 0.,    # [rad]
            "FR_hip_joint": -0.,   # [rad]
            "RR_hip_joint": -0.,   # [rad]

            "FL_thigh_joint": 0.64,     # [rad]
            "RL_thigh_joint": 0.64,   # [rad]
            "FR_thigh_joint": 0.64,     # [rad]
            "RR_thigh_joint": 0.64,   # [rad]

            "FL_calf_joint": -1.42,   # [rad]
            "RL_calf_joint": -1.42,    # [rad]
            "FR_calf_joint": -1.42,  # [rad]
            "RR_calf_joint": -1.42,    # [rad]
        }
        crouch_joint_angles = {
            "FL_hip_joint": 0.,    # [rad]
            "RL_hip_joint": 0.,    # [rad]
            "FR_hip_joint": -0.,   # [rad]
            "RR_hip_joint": -0.,   # [rad]

            "FL_thigh_joint": 0.6,     # [rad]
            "RL_thigh_joint": 0.6,   # [rad]
            "FR_thigh_joint": 0.72,     # [rad]
            "RR_thigh_joint": 0.72,   # [rad]

            "FL_calf_joint": -1.7,   # [rad]
            "RL_calf_joint": -1.7,    # [rad]
            "FR_calf_joint": -2.2,  # [rad]
            "RR_calf_joint": -2.2,    # [rad]
        }
        air_joint_angles = {
            "FL_hip_joint": 0.,    # [rad]
            "RL_hip_joint": 0.,    # [rad]
            "FR_hip_joint": -0.,   # [rad]
            "RR_hip_joint": -0.,   # [rad]

            "FL_thigh_joint": 1.397,     # [rad]
            "RL_thigh_joint": 1.397,   # [rad]
            "FR_thigh_joint": 1.397,     # [rad]
            "RR_thigh_joint": 1.397,   # [rad]

            "FL_calf_joint": -2.2,   # [rad]
            "RL_calf_joint": -2.2,    # [rad]
            "FR_calf_joint": -2.2,  # [rad]
            "RR_calf_joint": -2.2,    # [rad]
        }
        land_joint_angles = {
            "FL_hip_joint": 0.,    # [rad]
            "RL_hip_joint": 0.,    # [rad]
            "FR_hip_joint": -0.,   # [rad]
            "RR_hip_joint": -0.,   # [rad]

            "FL_thigh_joint": 0.72,     # [rad]
            "RL_thigh_joint": 0.72,   # [rad]
            "FR_thigh_joint": 0.6,     # [rad]
            "RR_thigh_joint": 0.6,   # [rad]

            "FL_calf_joint": -2.2,   # [rad]
            "RL_calf_joint": -2.2,    # [rad]
            "FR_calf_joint": -1.7,  # [rad]
            "RR_calf_joint": -1.7,    # [rad]
        }
        default_feet_pos = [[0.366, 0.233, -0.533],
                            [0.366, -0.233, -0.533],
                            [-0.319, 0.233, -0.533],
                            [-0.319, -0.233, -0.533]]

        randomize_start_xy = True
        rand_xy_range = 0.5 
        randomize_start_z = False
        rand_z_range = 0.02
        
    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'hip_joint': 150, 'thigh_joint': 150., 'calf_joint': 150}
        damping = {'hip_joint': 8.0, 'thigh_joint': 8.0, 'calf_joint': 8.0}
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = [0.25, 0.25, 0.25]
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4

    class terrain( LeggedRobotCfg.terrain ):
        mesh_type = 'trimesh'
        # mesh_type = 'plane'
        measure_heights = MeasuredPoint.measure_heights
        measured_points_around_root_x = MeasuredPoint.measured_points_around_root_x
        measured_points_around_root_y = MeasuredPoint.measured_points_around_root_y
        measured_points_around_feet_x = MeasuredPoint.measured_points_around_feet_x
        measured_points_around_feet_y = MeasuredPoint.measured_points_around_feet_y
        num_points_around_root = MeasuredPoint.num_points_around_root
        num_points_around_feet = MeasuredPoint.num_points_around_feet
        
        curriculum = True
        max_init_terrain_level = 0 # starting curriculum state
        terrain_length = 10.
        terrain_width = 10.
        platform = 4.
        num_rows= 10 # number of terrain rows (levels)
        num_cols = 20 # number of terrain cols (types)
        terrain_dict = {"flat": 0.3, 
                        "rough flat": 0.1,
                        "slope up": 0.1,
                        "slope down": 0.1, 
                        "rough slope up": 0.,
                        "rough slope down": 0.,
                        "stairs up": 0.2,
                        "stairs down": 0.2,
                        "rough stair up": 0.,
                        "rough stair down": 0.,
                        "discrete": 0., 
                        "wave": 0.0,}
        
        terrain_proportions = list(terrain_dict.values())

        rough_flat_range = [0.01, 0.05]  # meter
        slope_range = [0, 0.5]   # rad
        rough_slope_range = [0.005, 0.02]
        stair_width_range = [0.31, 0.31]
        stair_height_range = [0.05, 0.25]
        discrete_height_range = [0.05, 0.4]

        plot_flag = False #reward曲线图绘制
        debug_viz = False #脚步点云可视化显示

    class normalization( LeggedRobotCfg.normalization):
        class obs_scales:
            lin_vel = 0.75
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 1.0
            feet_cont_force = 0.002
            mass = 0.02
        clip_observations = 100.
        clip_actions = 100.
        contact_force_range = [0, 50]

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_com = True
        com_displacement_range = [[-0.05, 0.05],
                                  [-0.05, 0.05],
                                  [-0.05, 0.05]] 
        
        randomize_friction = True
        friction_range = [0.2, 1.5]
        
        randomize_restitution = True
        restitution_range = [0.2, 0.6]
        
        randomize_base_mass = True
        added_mass_range = [-5., 35.]  #kg
        
        randomize_link_mass = True
        added_link_mass_range = [0.8, 1.2]  #  multiplier
        
        randomize_link_com = False
        link_com_displacement_range = [ [-0.005, 0.005],
                                        [-0.005, 0.005],
                                        [-0.005, 0.005]]
        randomize_joint_armature = False
        joint_armature_range = [0.05,0.08]     # multiplier
        
        push_robots = False
        push_interval_s = 5
        update_step = 2000 * 24
        push_duration = [0, 0.1, 0.2, 0.3, 0.4]
        max_push_vel_xy = 1.0
        max_push_ang_vel = 0.3

        randomize_motor_offset = True           # each episode
        motor_offset_range = [-0.04, 0.04] # Offset to add to the motor angles
        
        randomize_pd_gains = True                   # each episode
        stiffness_multiplier_range = [0.7, 1.3]  # multiplier
        damping_multiplier_range = [0.7, 1.3]    # multiplier
        
        randomize_torque = True                  # each step
        torque_multiplier_range = [0.8, 1.2]     # multiplier
        
        randomize_coulomb_friction = True
        joint_coulomb_range = [0.2, 1.0]
        joint_viscous_range = [0.0, 0.5]
        
        add_lag = True                        # each step
        randomize_lag_timesteps = True
        lag_timesteps_range = [0, 4]

    class noise(LeggedRobotCfg.noise):
        add_noise = True
        noise_level = 1.0 # scales other values
        class noise_scales:
            dof_pos = 0.02
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05

    class rewards( LeggedRobotCfg.rewards ):
        tracking_sigma = 0.25   # tracking reward = exp(-error^2/sigma)
        soft_dof_pos_limit = 0.80
        base_height_target = 0.57
        only_positive_rewards = True # if true negative total rewards are clipped at zero (avoids early termination problems)
        max_feet_height_scale = 0.22  # default max feet height is 10cm. For higher or lower height, multiply scale.
        foot_radius = 0.042
        cycle_time = 0.7
        target_joint_pos_scale = [0.36, -0.36]
        min_dist = 0.45
        max_dist = 0.55
        using_heading_track_termination = False
        tracking_heading_time = 12 
        max_contact_force = 300. 
        class scales( LeggedRobotCfg.rewards.scales ):          
            # task     
            tracking_lin_vel = 3.5 
            # tracking_lin_vel_stair = 1.0
            tracking_ang_vel = 1.0

            # 正则项（2选1）
            lin_vel_z = -10.
            ang_vel_xy = -0.06
            orientation = -20
            dof_acc = -1.e-7
            torques = -1e-6
            # joint_power = -1e-6
            action_rate = -0.0005
            action_smoothness = -0.003
            # feet_pos_y = 0.15
            # feet_pos_z = 0.15

            # 物理限制约束
            dof_vel = -1e-4
            # stumble = -0.2
            feet_stumble_stair = -5

            # 步态
            # phase_vel = 3.
            # phase_force = 0.5
            collision = -2.5
            # stand_still = 0.3
            # feet_distance = 0.4
            base_height = -10.0 
            hip_pos_limits = -5.
            dof_pos_limits = -2.
            dof_pos_symmetry = 0.2
            # default_joint_pos = 0.5
            # feet_contact_number = 1
            # feet_height_tracking = 2.0
            feet_vel = -0.1
            feet_height_tracking_sin = 3
            # feet_vel_tracking = 0.8
            tracking_ref_dof_pos = 3
            # feet_contact_number = 1.0
            base_acc = -0.05
            # feet_contact_forces = -3e-3
            feet_contact_velocity = -1.0
            feet_slip =-0.3
            # feet_contact_velocity_z = -20
            # feet_contact_forces_square = -2e-6
            # feet_acc = -2e-3
            # feet_acc_z = -1e-2
            # feet_impact = 12
            # feet_contact_velocity = -20.0

            
    class commands(LeggedRobotCfg.commands):
        curriculum = True       # 是否使用速度指令课程
        using_new_curr = True   # 是否用新的课程
        swin_on_stairs = False
        swin_rate = 0.5
        swing_ratio = 0.5
        max_curriculum_linx = 1.5
        max_curriculum_liny = 0.6
        max_curriculum_yaw = 0.8
        max_curriculum_heading = 6.28
        num_update_step = 4     # 更新四次达到最大速度
        coe_curriculum_lin = 0.8   # coefficient of curriculum_vel
        coe_curriculum_yaw = 0.8   # coefficient of curriculum_yaw
        coe_envs_num = 0.8 
        update_command_counter = 4
        num_commands = 4 # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)

        heading_command = True # if true: compute ang vel command from heading error
        
        stand_com_threshold = 0.05
        stand_time_nostair = [[18, 20]]
        stand_time_stair = [[25, 25]]
        if_step = False

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-1.0, 1.0] # min max [m/s]
            lin_vel_y = [-0.5, 0.5]   # min max [m/s]
            ang_vel_yaw = [-0.8, 0.8]    # min max [rad/s]
            heading = [-3.14/2, 3.14/2]
            direct_facing_stair = True
            stair_heading = [-np.pi/2, 0, np.pi/2, np.pi]
            
        class ranges_onroughflat(LeggedRobotCfg.commands.ranges_onroughflat):
            lin_vel_x = [-1.0, 1.0] # min max [m/s]
            lin_vel_y = [-0.5, 0.5]   # min max [m/s]
            ang_vel_yaw = [-0.8, 0.8]    # min max [rad/s]
            heading = [-3.14, 3.14]

class P1CfgPPO( LeggedRobotCfgPPO ):
    runner_class_name = 'DWQOnPolicyRunner'
    seed = 1
    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        state_estimator_dims = [128, 64]
        state_estimator_output_dims = [3, 4, 1, 10]     # 3 velocity + 4 feet_height + 1 root_height + 10robot_para
        latent_output_dims = 16
        auto_encoder_dims = [64, 128]
        ref_value_idx = [59, 91, 95, 81]
        auto_encoder_input_dims = sum(state_estimator_output_dims) + latent_output_dims
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
        
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
        value_loss_coef= 1.0     
        surrogate_loss_coef= 1.0  
        estimation_loss_coef = {"est_vel_loss": 1.0,
                                "est_feet_height_loss": 1.0,
                                "est_root_height_loss": 1.0,
                                "est_robot_para_loss":1.0}      # 3 velocity + 4 feet_height + 1 root_height + 10 robot_para 
        est_obs_loss_coef=1.0    
        kl_loss_coef=1.0          
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 5.e-4        # 5.e-4
        beta_vae = 1.0
        bootstrap = False
        max_grad_norm = 0.5
        gamma = 0.99
        lam = 0.95
        # 是否分开更新显示估计网络
        update_estnn_separate = False
        # 是否开启对称项，开启时loss dup 二选一
        using_mirror_loss = True

          
    class runner( LeggedRobotCfgPPO.runner ):
        run_name = ''
        experiment_name = 'p1'
        algorithm_class_name = 'DWQPPO'
        policy_class_name = 'ActorCriticDWQ'
        max_iterations = 100000 # number of policy updates
        save_interval = 250
        num_steps_per_env = 24 # per iteration
        empirical_normalization = False
        normal_update_until = 1.0e8
        min_normalized_std = [0.05, 0.02, 0.05] * 4