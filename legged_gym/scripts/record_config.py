import os
import yaml
from legged_gym import LEGGED_GYM_ENVS_DIR,LEGGED_GYM_ROOT_DIR

# 定义所有需要的关节及其默认的 stiffness 和 damping 值
ALL_JOINTS = {
    'leg_l1_joint': {'stiffness': 55.0, 'damping': 5.0},
    'leg_r1_joint': {'stiffness': 55.0, 'damping': 5.0},
    'leg_l2_joint': {'stiffness': 55.0, 'damping': 3.0},
    'leg_r2_joint': {'stiffness': 55.0, 'damping': 3.0},
    'leg_l3_joint': {'stiffness': 60.0, 'damping': 6.0},
    'leg_r3_joint': {'stiffness': 60.0, 'damping': 6.0},
    'leg_l4_joint': {'stiffness': 85.0, 'damping': 7.0},
    'leg_r4_joint': {'stiffness': 85.0, 'damping': 7.0},
    'leg_l5_joint': {'stiffness': 30.0, 'damping': 0.2},
    'leg_r5_joint': {'stiffness': 30.0, 'damping': 0.2},
    'leg_l6_joint': {'stiffness': 30.0, 'damping': 0.2},
    'leg_r6_joint': {'stiffness': 30.0, 'damping': 0.2},
    'idx13_left_arm_joint1': {'stiffness': 200, 'damping': 4},
    'idx14_left_arm_joint2': {'stiffness': 200, 'damping': 0.1},
    'idx15_left_arm_joint3': {'stiffness': 200, 'damping': 0.1},
    'idx16_left_arm_joint4': {'stiffness': 200, 'damping': 4},
    'idx17_left_arm_joint5': {'stiffness': 200, 'damping': 0.1},
    'idx18_left_arm_joint6': {'stiffness': 200, 'damping': 0.1},
    'idx19_left_arm_joint7': {'stiffness': 200, 'damping': 0.1},
    'idx20_right_arm_joint1': {'stiffness': 200, 'damping': 4},
    'idx21_right_arm_joint2': {'stiffness': 200, 'damping': 0.1},
    'idx22_right_arm_joint3': {'stiffness': 200, 'damping': 0.1},
    'idx23_right_arm_joint4': {'stiffness': 200, 'damping': 4},
    'idx24_right_arm_joint5': {'stiffness': 200, 'damping': 0.1},
    'idx25_right_arm_joint6': {'stiffness': 200, 'damping': 0.1},
    'idx26_right_arm_joint7': {'stiffness': 200, 'damping': 0.1},
}

KEY_MAPPING = {
    '1_joint': ['leg_l1_joint', 'leg_r1_joint'],
    '2_joint': ['leg_l2_joint', 'leg_r2_joint'],
    '3_joint': ['leg_l3_joint', 'leg_r3_joint'],
    '4_joint': ['leg_l4_joint', 'leg_r4_joint'],
    '5_joint': ['leg_l5_joint', 'leg_r5_joint'],
    '6_joint': ['leg_l6_joint', 'leg_r6_joint'],
    'arm_joint1': ['idx13_left_arm_joint1', 'idx20_right_arm_joint1'],
    'arm_joint4': ['idx16_left_arm_joint4', 'idx23_right_arm_joint4'],
    # 对于未在 stiffness 和 damping 中指定的手臂关节，我们可以直接使用键名映射
}


def export_to_yaml(config_class, filename='amp.yaml'):
    # 根据 has_sin_cos 和 has_ref 的值设置 observations_type
    has_sin_cos = getattr(config_class.env, 'has_sin_cos', False)
    has_ref = getattr(config_class.env, 'has_ref', False)
    has_diff = getattr(config_class.env, 'has_diff', False)
    if has_sin_cos and has_ref:
        observations_type = 1
    elif has_sin_cos and has_diff:
        observations_type = 2
    elif has_sin_cos:
        observations_type = 0
    else:
        observations_type = 'default'
    
    arm_dof_input = None
    if config_class.env.num_actions == 12:
        arm_dof_input = False
    else:
        arm_dof_input = True

    # 初始化 stiffness 和 damping 字典
    stiffness_mapped = {}
    damping_mapped = {}
    # 首先，将所有关节的默认值填入字典
    for joint_name, joint_params in ALL_JOINTS.items():
        stiffness_mapped[joint_name] = joint_params['stiffness']
        damping_mapped[joint_name] = joint_params['damping']

    # 然后，用 config_class 中的值覆盖默认值
    for key, value in config_class.control.stiffness.items():
        mapped_keys = KEY_MAPPING.get(key, [key])
        for mapped_key in mapped_keys:
            stiffness_mapped[mapped_key] = value  # 用指定的值覆盖默认值

    for key, value in config_class.control.damping.items():
        mapped_keys = KEY_MAPPING.get(key, [key])
        for mapped_key in mapped_keys:
            damping_mapped[mapped_key] = value  # 用指定的值覆盖默认值

    # 创建 control 字典
    control_dict = {
        'stiffness': stiffness_mapped,
        'damping': damping_mapped,
        'action_scale': config_class.control.action_scale,
        'decimation': config_class.control.decimation,
    }

    # 生成 config_data
    config_data = {
        'LeggedRobotCfg': {
            'init_state': {
                'default_joint_angle': {key: value for key, value in config_class.init_state.default_joint_angles.items() if 'leg_' in key},
                'default_arm_joint_angle': {
                    'idx13_left_arm_joint1': -0.0,
                    'idx14_left_arm_joint2': 0.0,
                    'idx15_left_arm_joint3': 0.0,
                    'idx16_left_arm_joint4': 0.0,
                    'idx17_left_arm_joint5': 0.0,
                    'idx18_left_arm_joint6': 0.0,
                    'idx19_left_arm_joint7': 0.0,
                    'idx20_right_arm_joint1': -0.0,
                    'idx21_right_arm_joint2': 0.0,
                    'idx22_right_arm_joint3': 0.0,
                    'idx23_right_arm_joint4': 0.0,
                    'idx24_right_arm_joint5': 0.0,
                    'idx25_right_arm_joint6': 0.0,
                    'idx26_right_arm_joint7': 0.0,
                },
            },
            'control': control_dict,
            'normalization': {
                'clip_scales': {
                    'clip_observations': config_class.normalization.clip_observations,
                    'clip_actions': config_class.normalization.clip_actions,
                },
                'obs_scales': {
                    'ang_vel': config_class.normalization.obs_scales.ang_vel,
                    'dof_pos': config_class.normalization.obs_scales.dof_pos,
                    'dof_vel': config_class.normalization.obs_scales.dof_vel,
                    'height_measurements': config_class.normalization.obs_scales.height_measurements,
                    'lin_vel': config_class.normalization.obs_scales.lin_vel,
                }
            },
            'size': {
                'actions_size': config_class.env.num_actions,
                'observations_size': config_class.env.num_proprio_obs,
                'observations_type': observations_type,
                'num_hist': config_class.env.actor_obs_hist_steps,
            },
            'mode': {
                'sw_mode': True,
                'cmd_threshold': 0.05,
                'ang_vel_threshold': 100000,
                'angle_threshold': 0.1,
            },
            'filter': {
                'filt_action': True,
                'sample_rate': 100,
                'cutoff_freq': 3.0,
            },
            'lie_mode': {
                'kp': 30,
                'kd': 1,
                'ankle_kp': 30,
                'ankle_kd': 0.01,
            },
            'stand_mode': {
                'kp': 80,
                'kd': 1,
                'ankle_kp': 30,
                'ankle_kd': 0.1,
            }
        }
    }

    # 将 config_data 写入 YAML 文件
    with open(filename, 'w') as yaml_file:
        yaml.dump(config_data, yaml_file, default_flow_style=False, sort_keys=False)

def record_config(log_root, env_cfg, urdf_path, name="x30"):
    log_dir=log_root
    os.makedirs(log_dir, exist_ok=True)

    str_config = name + '_config.txt'
    file_path1=os.path.join(log_dir, str_config)
    file_path2=os.path.join(log_dir, 'legged_robot_config.txt')
    file_path5=os.path.join(log_dir, 'legged_robot.txt')
    str_urdf = urdf_path.split('/')[-1]
    file_path3=os.path.join(log_dir, str_urdf)
    
    str_config1 = name + '_env.txt'
    file_path4=os.path.join(log_dir, str_config1)
    
    root1 = name.split('_')[0]

    root_path1 = os.path.join(LEGGED_GYM_ENVS_DIR, root1, name + '_config.py')
    root_path2 = os.path.join(LEGGED_GYM_ENVS_DIR, 'base', 'legged_robot_config.py')
    root_path3 = urdf_path.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
    root_path4 = os.path.join(LEGGED_GYM_ENVS_DIR, root1, name + '_env.py')
    root_path5 = os.path.join(LEGGED_GYM_ENVS_DIR, 'base', 'legged_robot.py')

    root_paths = [root_path1, root_path2, root_path3, root_path4, root_path5]
    file_paths = [file_path1, file_path2, file_path3, file_path4, file_path5]

    for root_path, file_path in zip(root_paths, file_paths):
        if os.path.exists(root_path):
            with open(root_path, 'r', encoding='utf-8') as file:
                content = file.read()

            with open(file_path, 'w', encoding='utf-8') as file:
                file.write(content)
    yaml_path = os.path.join(log_dir, name.split("_")[0] +'_amp.yaml')

    export_to_yaml(env_cfg,yaml_path)