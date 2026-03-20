import numpy as np

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class MeasuredPoint:
    # 指定测量点的范围
    measure_heights = True # 是否测量地形高度
    measured_points_around_root_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line) # 测量点x坐标
    measured_points_around_root_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5] # 测量点y坐标
    num_points_around_root = len(measured_points_around_root_x)*len(measured_points_around_root_y) # 测量点总数
    measured_points_around_feet_x = [-0.06, -0.03, 0, 0.03, 0.06] # 测量点x坐标
    measured_points_around_feet_y = [-0.06, -0.03, 0, 0.03, 0.06] # 测量点y坐标
    num_points_around_feet = len(measured_points_around_feet_x)*len(measured_points_around_feet_y)*4    #两个脚 测量点总数

class Go2wCfg( LeggedRobotCfg ):
    class env( LeggedRobotCfg.env ): # 环境配置
        num_envs = 4096 #并行训练 4096 个机器人
        actor_obs_hist_steps = 6  # Number of steps of history to include. Actor 会看到当前帧以及过去 5 帧的数据
        num_observations = 330   # Actor 网络（策略网络） 每一帧输入数据的总维度 由 “单帧观测维度” 乘以 “历史时间步长” 得到
        num_proprio_obs = 55  # 本体状态观测维度
        critic_obs_hist_steps = 1   #critic网络（评论家）也可以加历史信息 1表示不加历史信息
        single_num_privileged_obs = 48 + num_proprio_obs  # 48 是 “机器人本体状态” 的维度，num_proprio_obs 是 “本体状态观测维度”
        num_privileged_obs = single_num_privileged_obs * critic_obs_hist_steps  # “privileged观测” 的维度 由 “单帧privileged观测维度” 乘以 “历史时间步长” 得到
        num_actions = 16      # 动作空间维度
        using_terrain_height_around_feet = True  # 是否使用足端周围地形高度
        using_feet_height = True  # 是否使用足端高度
        using_root_height = True  # 是否使用根高度
        single_num_terrain_obs = MeasuredPoint.num_points_around_root       # terrain_heights_around_root + terrain_heights_around_feet + 足端高度feet_height + root_height 地形高度观测维度
        if using_terrain_height_around_feet: # 如果使用足端周围地形高度，则地形高度观测维度增加 足端周围地形高度观测维度
            single_num_terrain_obs += MeasuredPoint.num_points_around_feet # 足端周围地形高度观测维度
        if using_feet_height: # 如果使用足端高度，则地形高度观测维度增加 足端高度观测维度
            single_num_terrain_obs += 4 # 足端高度观测维度
        if using_root_height: # 如果使用根高度，则地形高度观测维度增加 根高度观测维度
            single_num_terrain_obs += 1 # 根高度观测维度
        num_terrain_obs = single_num_terrain_obs * critic_obs_hist_steps  # 地形高度观测维度 由 “单帧地形高度观测维度” 乘以 “历史时间步长” 得到
        
        num_dof = 16 # 关节自由度维度
        num_phase_obs = 2 # 相位观测维度
        num_angle_obs = 6 # 角度观测维度
        phase_mirror_index = [0, 1] # 相位观测镜像索引
        command_mirror_index = [0,1,2] # 命令观测镜像索引
        dof_pos_mirror_index = [3,4,5,0,1,2,9,10,11,6,7,8] # 关节位置观测镜像索引
        dof_mirror_index = [4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11] # 关节速度观测镜像索引
        angle_mirror_index = [0,1,2,3,4,5] # 角度观测镜像索引
        command_mirror_index = [0,1,2] # 命令观测镜像索引
        obs_mirror_index = phase_mirror_index # 观测镜像索引
        num_obs_mirror = len(phase_mirror_index) # 观测镜像索引总数
        for i in command_mirror_index: # 命令观测镜像索引
            obs_mirror_index.append(num_obs_mirror +i)
        num_obs_mirror += len(command_mirror_index)
        for i in dof_pos_mirror_index:
            obs_mirror_index.append(num_obs_mirror +i)
        num_obs_mirror += len(dof_pos_mirror_index)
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
        dof_pos_mirror_signs = [-1,1,1] * 4
        dof_mirror_signs = [-1,1,1,1] * 4
        angle_mirror_signs = [-1,1,-1,1,-1,1]
        obs_mirror_signs = phase_mirror_signs + command_mirror_signs + dof_pos_mirror_signs + dof_mirror_signs*2 + angle_mirror_signs
        
        action_mirror_index = dof_mirror_index
        action_mirror_signs = dof_mirror_signs

    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2w/urdf/go2w.urdf'
        foot_name = "foot"
        penalize_contacts_on = [ "thigh", "calf"]
        terminate_after_contacts_on = []
        self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter
        flip_visual_attachments = True
        fix_base_link = False
        replace_cylinder_with_capsule = False
        
        trunk_link_name = []
        leg_joint_name = ["FL_thigh_joint", "FL_calf_joint", "FL_foot_fixed"] #指定一条腿的就行
        
        robot_para = [0.1168, 0.3000, 0.3100, 0.2*1.4300, 0.2*4.0809, 0.2*0.7139, 0.4600, 0.2600, 0.1800]   # leg_length(3) + leg_mass(3) + trunk_size(3) + trunk_mass（auto calculate in env）
        hip_idx = [0, 4, 8, 12]
        thigh_idx = [1, 5, 9, 13]
        thigh_idx_f = [1, 5]
        thigh_idx_r = [9, 13]
        calf_idx = [2, 6, 10, 14]
        calf_idx_f = [2, 6]
        calf_idx_r = [10, 14]
        wheel_idx = [3, 7, 11, 15]
        dof_vel_limit = [17.5, 17.5, 16.1,70]
        torque_limit = [23, 23, 23,23]
        power_limit = [300, 300, 450]
        soft_dof_vel_limit = 1
        soft_torque_limit = 1
        soft_power_limit = 1
        
    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.45]     # x,y,z [m]        #z :0.44
        default_joint_angles = {   # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.0,
            'RL_hip_joint': 0.0,
            'FR_hip_joint': 0.0,
            'RR_hip_joint': 0.0,

            'FL_thigh_joint': 0.8,
            'RL_thigh_joint': 0.8,
            'FR_thigh_joint': 0.8,
            'RR_thigh_joint': 0.8,

            'FL_calf_joint': -1.5,
            'RL_calf_joint': -1.5,
            'FR_calf_joint': -1.5,
            'RR_calf_joint': -1.5,

            'FL_foot_joint': 0.0,
            'RL_foot_joint': 0.0,
            'FR_foot_joint': 0.0,
            'RR_foot_joint': 0.0,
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
        control_type = {'hip_joint': "P", 'thigh_joint': "P", 'calf_joint': "P",'foot_joint': "V"} # P: position, V: velocity, T: torques
        stiffness = {'hip_joint': 30, 'thigh_joint': 30., 'calf_joint': 30, 'foot_joint': 0}
        damping = {'hip_joint': 1.2, 'thigh_joint': 1.2, 'calf_joint': 1.2, 'foot_joint': 0.4}
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = [0.125, 0.25, 0.25, 8]
        action_scale_v = 8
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
        terrain_dict = {"flat": 0.1,
                        "rough flat": 0.08,
                        "slope up": 0.08,
                        "slope down": 0.08,
                        "rough slope up": 0.06,
                        "rough slope down": 0.06,
                        "stairs up": 0.12,
                        "stairs down": 0.12,
                        "rough stair up": 0.06,
                        "rough stair down": 0.06,
                        "discrete": 0.04,
                        "wave": 0.05,
                        "gap": 0.,
                        "pit": 0.,
                        "walled platform": 0.09}
        
        terrain_proportions = list(terrain_dict.values())

        rough_flat_range = [0.01, 0.05]  # meter
        slope_range = [0, 0.5]   # rad
        rough_slope_range = [0.005, 0.02]
        stair_width_range = [0.31, 0.31]
        stair_height_range = [0.05, 0.25]
        discrete_height_range = [0.1, 0.4]

        plot_flag = False #reward曲线图绘制
        debug_viz = False #脚步点云可视化显示

    class normalization( LeggedRobotCfg.normalization):
        class obs_scales:
            lin_vel = 2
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
        friction_range = [0.1, 3.5]
        
        randomize_restitution = True
        restitution_range = [0.2, 0.6]
        
        randomize_base_mass = True
        added_mass_range = [-2., 2.]  #kg
        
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

        randomize_motor_offset = False           # each episode
        motor_offset_range = [-0.04, 0.04] # Offset to add to the motor angles
        
        randomize_pd_gains = False                   # each episode
        stiffness_multiplier_range = [0.7, 1.3]  # multiplier
        damping_multiplier_range = [0.7, 1.3]    # multiplier
        
        randomize_torque = False                  # each step
        torque_multiplier_range = [0.8, 1.2]     # multiplier
        
        randomize_coulomb_friction = False
        joint_coulomb_range = [0.2, 1.0]
        joint_viscous_range = [0.0, 0.5]
        
        add_lag = True                        # each step
        randomize_lag_timesteps = True
        lag_timesteps_range = [0, 6]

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
        base_height_target = 0.40
        only_positive_rewards = True # if true negative total rewards are clipped at zero (avoids early termination problems)
        max_feet_height_scale = 0.14  # default max feet height is 10cm. For higher or lower height, multiply scale.
        foot_radius = 0.045
        cycle_time = 0.7
        target_joint_pos_scale = [0.25, -0.25]
        min_dist = 0.45
        max_dist = 0.55
        using_heading_track_termination = False
        tracking_heading_time = 12 
        max_contact_force = 300. 
        class scales( LeggedRobotCfg.rewards.scales ):          
            # task     
            tracking_lin_vel = 3.5 
            tracking_lin_vel_stair = 2.0
            tracking_lin_vel_walled_platform = 1.5
            tracking_ang_vel = 2.0
            base_uprightness = 0.1

            # 正则项（2选1）
            lin_vel_z = -5.
            ang_vel_xy = -0.001
            orientation = -5
            dof_acc = -1.e-7
            dof_acc_wheel = -1.e-8
            torques = -1e-5
            # joint_power = -1e-6
            action_rate = -0.005  # -0.001
            action_smoothness = -0.005  # -0.001
            # feet_pos_y = 0.15
            # feet_pos_z = 0.15

            # 物理限制约束
            dof_vel = -1e-4
            dof_wheel_vel = -1e-5
            # stumble = -0.2    
            # feet_stumble_stair = -5

            # 步态
            # phase_vel = 3.
            # phase_force = 0.5
            collision = -0.1
            # stand_still = 2
            # feet_distance = 0.4
            base_height = -1.0 
            hip_pos_limits = -3.
            dof_pos_limits = -1.
            joint_pos_penalty = -0.2
            # feet_contact = 1
            hip_vel_limit = - 1e-3
            thigh_vel_limit = - 1e-3
            calf_vel_limit = - 1e-3
            wheel_vel_limit = - 1e-3
            fly_no_vel = -1e-3
            calf_torque_limit = -1e-2
            hip_torque_limit = -1e-2
            thigh_torque_limit = -1e-2
            # dof_pos_symmetry = 0.2
            # default_joint_pos = 0.5
            # feet_contact_number = 1
            # feet_height_tracking = 2.0
            # feet_vel = -1e-3
            feet_height_tracking_sin = 3
            # feet_vel_tracking = 3
            tracking_ref_dof_pos = 3
            stand_dof_vel = -1e-3
            # feet_contact_number = 1.0
            base_acc = -0.05
            # feet_contact_forces = -3e-3
            # feet_contact_velocity = -1.0
            # feet_slip =-0.3


            
    class commands(LeggedRobotCfg.commands):
        curriculum = True       # 是否使用速度指令课程
        using_new_curr = True   # 是否用新的课程
        swin_on_stairs = True
        swin_rate = 0.5
        swing_ratio = 0.5
        max_curriculum_linx = 1.5
        max_curriculum_liny = 0.6
        max_curriculum_yaw = 1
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
            lin_vel_x = [-1., 1.] # min max [m/s]
            lin_vel_y = [-0.5, 0.5]   # min max [m/s]
            ang_vel_yaw = [-1, 1]    # min max [rad/s]
            heading = [-3.14/2, 3.14/2]
            direct_facing_stair = True
            stair_heading = [-np.pi/2, 0, np.pi/2, np.pi]
            
        class ranges_onroughflat(LeggedRobotCfg.commands.ranges_onroughflat):
            lin_vel_x = [-1., 1.] # min max [m/s]
            lin_vel_y = [-0.5, 0.5]   # min max [m/s]
            ang_vel_yaw = [-1, 1]    # min max [rad/s]
            heading = [-3.14, 3.14]

class Go2wCfgPPO( LeggedRobotCfgPPO ):
    runner_class_name = 'DWQOnPolicyRunner'
    seed = 1
    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        state_estimator_dims = [128, 64]
        state_estimator_output_dims = [3]     # 3 velocity + 4 feet_height + 1 root_height + 10robot_para
        latent_output_dims = 16
        auto_encoder_dims = [64, 128]
        ref_value_idx = [71]
        auto_encoder_input_dims = sum(state_estimator_output_dims) + latent_output_dims
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
        
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
        value_loss_coef= 1.0     
        surrogate_loss_coef= 1.0  
        estimation_loss_coef = {"est_vel_loss": 1.0}      # 3 velocity + 4 feet_height + 1 root_height + 10 robot_para 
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
        experiment_name = 'go2w'
        algorithm_class_name = 'DWQPPO'
        policy_class_name = 'ActorCriticDWQ'
        max_iterations = 100000 # number of policy updates
        save_interval = 250
        num_steps_per_env = 24 # per iteration
        empirical_normalization = False
        normal_update_until = 1.0e8
        min_normalized_std = [0.05, 0.02, 0.05, 0.00000001] * 4