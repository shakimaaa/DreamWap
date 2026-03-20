

from .base_config import BaseConfig
import numpy as np
from typing import Tuple, List
class MeasuredPoint:
    # 指定测量点的范围
    measure_heights = True
    measured_points_around_root_x = [-1.3, -1.2, -1.1, -1.0, -0.9,-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3] # 1mx1.6m rectangle (without center line)
    measured_points_around_root_y = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    num_points_around_root = len(measured_points_around_root_x)*len(measured_points_around_root_y)
    measured_points_around_feet_x = [-0.06, -0.03, 0, 0.03, 0.06]
    measured_points_around_feet_y = [-0.06, -0.03, 0, 0.03, 0.06]
    num_points_around_feet = len(measured_points_around_feet_x)*len(measured_points_around_feet_y)*4    #两个脚

class LeggedRobotCfg(BaseConfig):
    class env:
        num_envs = 4096
        actor_obs_hist_steps = 6  # Number of steps of history to include.
        num_observations = 238
        num_proprio_obs = 45
        critic_obs_hist_steps = 1   #critic网络也可以加历史信息
        single_num_privileged_obs = 54
        num_privileged_obs = single_num_privileged_obs * critic_obs_hist_steps      #54  #60
        single_num_terrain_obs = 187 + 100 + 4 + 1        # 粗height map + 细height map + 足端高度 + root高度
        num_terrain_obs = single_num_terrain_obs * critic_obs_hist_steps
        num_actions = 12
        env_spacing = 2  # not used with heightfields/trimeshes 
        send_timeouts = True # send time out information to the algorithm
        episode_length_s = 20 # episode length in seconds
        reference_state_initialization = False # initialize state from reference data
        reference_state_initialization_prob = 0.85

    class terrain:
        mesh_type = 'trimesh' # "heightfield" # none, plane, heightfield or trimesh
        horizontal_scale = 0.1 # [m]
        vertical_scale = 0.005 # [m]
        border_size = 25 # [m]
        curriculum = True
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.
        # rough terrain only:
        measure_heights = True
        measured_points_around_root_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line)
        measured_points_around_root_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        num_points_around_root = len(measured_points_around_root_x) * len(measured_points_around_root_y)
        measured_points_around_feet_x = [-0.06, -0.03, 0, 0.03, 0.06]
        measured_points_around_feet_y = [-0.06, -0.03, 0, 0.03, 0.06]
        num_points_around_feet = len(measured_points_around_feet_x) * len(measured_points_around_feet_y)
        selected = False # select a unique terrain type and pass all arguments
        terrain_kwargs = None # Dict of arguments for selected terrain
        max_init_terrain_level = 3 # starting curriculum state
        terrain_length = 8.
        terrain_width = 8.
        platform = 3.
        num_rows= 10 # number of terrain rows (levels)
        num_cols = 20 # number of terrain cols (types)

        terrain_dict = {"flat": 0.15, 
                        "rough flat": 0.15,
                        "slope up": 0.05,
                        "slope down": 0.05, 
                        "rough slope up": 0.0,
                        "rough slope down": 0.0, 
                        "stairs up": 0.35, 
                        "stairs down": 0.25,
                        "discrete": 0.0, 
                        "wave": 0.0,}
        terrain_proportions = list(terrain_dict.values())

        rough_flat_range = [0.005, 0.02]  # meter
        slope_range = [0, 0.4]   # rad
        rough_slope_range = [0.005, 0.02]
        stair_width_range = [0.25, 0.25]
        stair_height_range = [0.01, 0.1]
        discrete_height_range = [0.05, 0.25]

        plot_flag=False #reward曲线图绘制
        debug_viz = False #脚步点云可视化显示
        
        # trimesh only:
        slope_treshold = 0.75 # slopes above this threshold will be corrected to vertical surfaces
    
    class terrain_unity:
        terrain_file = '/home/sam/RL_code/DreamWaq/legged_gym/utils/map/locomotion_map_v5.obj'
        translation: Tuple = (-30.0, -30.0, 0.0)
        env_origin_pattern:str = "pointpairs_file" # "point" or "grid" or "pointpairs_file" or "pointpairs_with_level_file"
        border_size = 25  # [m]
        horizontal_scale = 0.1  # [m]
        vertical_scale = 0.005  # [m]
        class grid_pattern:
            env_spacing:float = 2.0
            x_offset:float = -80.0
            y_offset:float = -80.0
        class point_pattern:
            env_origins:List = [(0.0, 0.0, 0.0)]
        class pointpairs_file_pattern:
            file_root="terrain/plane_map" # do not start with "/"
        class pointpairs_with_level_file_pattern:
            file_root="terrain/navigation_map_v2"# do not start with "/"
            terrain_weights = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.6, 5:1.2, 6:0.1, 7:0.1, 8:0.1, 9:0.1, 10:0.1, 11:0.0,12:0.0,13:0.0,14:0.0 }
            max_terrain_level = 3
            curriculum = True


    class commands:
        curriculum = True       # 是否使用速度指令课程
        using_new_curr = True   # 是否用新的课程
        swin_on_stairs = False
        swin_rate = 0.5
        max_curriculum_linx = 3.0
        max_curriculum_liny = 1.0
        max_curriculum_yaw = 5.0
        max_curriculum_heading = 6.28
        num_update_step = 4     # 更新四次达到最大速度
        update_command_counter = 20
        coe_curriculum_lin = 0.7  #coefficient of curriculum_vel
        coe_curriculum_yaw = 0.7  #coefficient of curriculum_yawng
        num_commands = 4 # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        resampling_time = 10. # time before command are changed[s]
        heading_command = True # if true: compute ang vel command from heading error
        if_step = False
        class ranges:
            lin_vel_x = [-1.0, 1.0] # min max [m/s]
            lin_vel_y = [-1.0, 1.0]   # min max [m/s]
            ang_vel_yaw = [-1, 1]    # min max [rad/s]
            heading = [-3.14, 3.14]
            stair_heading = [-np.pi/2, 0, np.pi/2, np.pi]
            
        class ranges_onroughflat:
            lin_vel_x = [-1.0, 1.0] # min max [m/s]
            lin_vel_y = [-0.4, 0.4]   # min max [m/s]
            ang_vel_yaw = [-1.0, 1.0]    # min max [rad/s]
            heading = [-1.57, 1.57]
            stair_heading = [-np.pi/2, 0, np.pi/2, np.pi]

    class init_state:
        pos = [0.0, 0.0, 1.] # x,y,z [m]
        rot = [0.0, 0.0, 0.0, 1.0] # x,y,z,w [quat]
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]
        default_joint_angles = { # target angles when action = 0.0
            "joint_a": 0., 
            "joint_b": 0.}

    class control:
        control_type = 'P' # P: position, V: velocity, T: torques
        # PD Drive parameters:
        stiffness = {'joint_a': 10.0, 'joint_b': 15.}  # [N*m/rad]
        damping = {'joint_a': 1.0, 'joint_b': 1.5}     # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.5
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4

    class asset:
        file = ""
        foot_name = "None" # name of the feet bodies, used to index body state and contact force tensors
        penalize_contacts_on = []
        terminate_after_contacts_on = []
        disable_gravity = False
        collapse_fixed_joints = True # merge bodies connected by fixed joints. Specific fixed joints can be kept by adding " <... dont_collapse="true">
        fix_base_link = False # fixe the base of the robot
        default_dof_drive_mode = 3 # see GymDofDriveModeFlags (0 is none, 1 is pos tgt, 2 is vel tgt, 3 effort)
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
        replace_cylinder_with_capsule = True # replace collision cylinders with capsules, leads to faster/more stable simulation
        flip_visual_attachments = True # Some .obj meshes must be flipped from y-up to z-up
        
        density = 0.001
        angular_damping = 0.
        linear_damping = 0.
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.
        thickness = 0.01
        

    class domain_rand:
        randomize_com = False
        com_displacement_range = [[-0.1, 0.1],
                                  [-0.1, 0.1],
                                  [-0.1, 0.1]]
        
        randomize_friction = False
        friction_range = [0.5, 1.25]
        
        randomize_restitution = False
        restitution_range = [0.0, 1.0]
        
        randomize_base_mass = False
        added_mass_range = [-1., 1.]  #kg
        
        randomize_link_mass = False
        added_link_mass_range = [0.7, 1.3]  # # multiplier
        
        randomize_link_com = False
        link_com_displacement_range = [[-0.005, 0.005],
                                  [-0.005, 0.005],
                                  [-0.005, 0.005]]
        
        randomize_base_inertia = False
        base_inertial_range = [[0.98,1.02],
                               [0.98,1.02],
                               [0.98,1.02]]
        
        randomize_link_inertia = False
        link_inertial_range = [[0.98,1.02],
                               [0.98,1.02],
                               [0.98,1.02]]
        
        push_robots = False
        push_interval_s = 5
        update_step = 2000 * 24
        push_duration = [0, 0.1, 0.2, 0.3]
        max_push_vel_xy = 0.5
        max_push_ang_vel = 0.2
        
        randomize_motor_offset = False
        motor_offset_range = [-0.02, 0.02] # Offset to add to the motor angles
        
        randomize_pd_gains = False
        stiffness_multiplier_range = [0.9, 1.1]  # multiplier
        damping_multiplier_range = [0.9, 1.1]    # multiplier
        
        randomize_torque = False
        torque_multiplier_range = [0.8, 1.2]     # multiplier
        
        randomize_joint_friction = False
        joint_friction_range = [0.0, 0.04]
        
        randomize_joint_damping = False
        joint_damping_range = [0.0, 0.01]
        
        randomize_joint_armature = False
        joint_armature_range = [0.0,0.0]     # multiplier
        
        add_lag = False
        randomize_lag_timesteps = False
        lag_timesteps_range = [2, 6]

        randomize_coulomb_friction = False
        joint_coulomb_range = [0.1, 1.0]
        joint_viscous_range = [0.1, 0.7]  
        
        add_dof_lag = False                # 这个是接收信号（dof_pos和dof_vel)的延迟,dof_pos 和dof_vel延迟一样
        randomize_dof_lag_timesteps = False            # always True
        dof_lag_timesteps_range = [0, 2]   #单位 dt
        
        add_dof_pos_vel_lag = False        # 这个是接收信号（dof_pos和dof_vel)的延迟,dof_pos 和dof_vel延迟不同, 跟add_dof_lag互斥，二选一，一般不用
        randomize_dof_pos_lag_timesteps = False                   # always True
        dof_pos_lag_timesteps_range = [0, 2]        #单位 dt
        randomize_dof_vel_lag_timesteps = False                   # always True
        dof_vel_lag_timesteps_range = [0, 2]        #单位 dt
        
        add_imu_lag = False                    # 这个是 imu 的延迟
        randomize_imu_lag_timesteps = False                  # always True
        imu_lag_timesteps_range = [0, 2]      #单位 dt

    class rewards:
        class scales:
            termination = -0.0
            tracking_lin_vel = 0.0
            tracking_ang_vel = 0.0
            lin_vel_z = -0.0
            ang_vel_xy = -0.0
            orientation = -0.
            torques = -0.0
            dof_vel = -0.0
            dof_acc = -0.0
            base_height = -0. 
            feet_air_time =  0.
            collision = -0.
            feet_stumble = -0.0 
            action_rate = -0.
            stand_still = -0.

        only_positive_rewards = True # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_sigma = 0.14 # tracking reward = exp(-error^2/sigma)
        soft_dof_pos_limit = 1. # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 1.
        soft_torque_limit = 1.
        base_height_target = 1.
        max_contact_force = 350. # forces above this value are penalized

    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
            feet_cont_force = 0.002
            mass = 0.025
        clip_observations = 100.
        clip_actions = 100.

    class noise:
        add_noise = True
        noise_level = 1.0 # scales other values
        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            friction = 0.05
            restitution = 0.05
            contact_force = 0.05
            external_force = 0.05
            com_pos = 0.05
            com_mass = 0.05
            height_measurements = 0.1

    # viewer camera:
    class viewer:
        ref_env = 0
        pos = [10, 0, 6]  # [m]
        lookat = [11., 5, 3.]  # [m]

    class sim:
        dt =  0.005
        substeps = 1
        gravity = [0., 0. ,-9.81]  # [m/s^2]
        up_axis = 1  # 0 is y, 1 is z

        class physx:
            num_threads = 10
            solver_type = 1  # 0: pgs, 1: tgs
            num_position_iterations = 4
            num_velocity_iterations = 0
            contact_offset = 0.01  # [m]
            rest_offset = 0.0   # [m]
            bounce_threshold_velocity = 0.5 #0.5 [m/s]
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2**23 #2**24 -> needed for 8000 envs and more
            default_buffer_size_multiplier = 5
            contact_collection = 2 # 0: never, 1: last sub-step, 2: all sub-steps (default=2)

class LeggedRobotCfgPPO(BaseConfig):
    seed = 1
    runner_class_name = 'OnPolicyRunner'
    class policy:
        init_noise_std = 1.0
        fixed_std=False
        actor_hidden_dims = [256, 128, 64]
        critic_hidden_dims = [512, 256, 128]
        privileged_encoder_output_dims = 8
        terrain_encoder_output_dims = 16
        privileged_hidden_dims = [64,32]
        terrain_hidden_dims = [256,128]
        student_encoder_hidden_dims=[256,128]
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
        # only for 'ActorCriticRecurrent':
        rnn_type = 'lstm'
        rnn_hidden_size = 256
        rnn_num_layers = 3
        
    class algorithm:
        # training params
        value_loss_coef = 1.0
        surrogate_loss_coef=1.0
        # est_vel_loss_coef=1.0
        # est_obs_loss_coef=1.0
        # kl_loss_coef=1.0
        # amp_loss_coef = 1.0
        # grad_pen_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4 # mini batch size = num_envs*nsteps / nminibatches
        learning_rate = 1.e-4 #5.e-4
        schedule = 'adaptive' # could be adaptive, fixed
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.

    class runner:
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'PPO'
        num_steps_per_env = 24 # per iteration
        max_iterations = 1500 # number of policy updates

        # logging
        save_interval = 100 # check for potential saves every this many iterations
        experiment_name = 'test'
        run_name = ''
        # load and resume
        resume = False
        load_run = -1 # -1 = last run
        checkpoint = -1 # -1 = last saved model
        resume_path = None # updated from load_run and chkpt
        load_collect_file = -1 # -1 = last run