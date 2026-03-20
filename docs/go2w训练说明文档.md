# go2w 训练说明文档（完整版）

> 本文档汇总 go2w 训练入口、环境/奖励函数、配置参数及调参建议，可直接复制到谷歌文档保存。

---

## 一、训练在做什么（总览）

训练循环本质是反复执行：

- **策略网络**根据当前观测输出动作 `actions`
- **环境**用 `actions` 计算力矩、推进物理仿真、计算奖励与新观测、判断是否终止并 reset
- **算法**把 rollout 存起来、算 return、再做梯度更新
- 定期保存模型与记录日志

对应代码链路：

- `legged_gym/scripts/train.py: train(args)`  
  → `task_registry.make_env(...)` 创建 Go2WEnv  
  → `task_registry.make_alg_runner(...)` 创建 DWQOnPolicyRunner  
  → `ppo_runner.learn(...)` 进入训练循环
- `DWQOnPolicyRunner.learn(...)` 每轮：  
  `alg.act(...)` 出动作 → `env.step(actions)` 推仿真、算 reward/obs/done → `alg.update()` 更新网络

---

## 二、如何启动训练

### 2.1 启动脚本

- **脚本**：`run_train.sh`
- **作用**：激活 conda 环境，设置 LD_LIBRARY_PATH 与 PYTHONPATH，运行 `legged_gym/scripts/train.py`
- **用法示例**：`./run_train.sh --task=go2w --num_envs=4096 --rl_device=cuda:0`

### 2.2 命令行参数（会覆盖配置文件）

| 参数 | 作用 | 说明 |
|------|------|------|
| --task | 任务名 | 设为 go2w 时使用 Go2WEnv + Go2wCfg + Go2wCfgPPO |
| --num_envs | 并行环境数 | 覆盖 Go2wCfg.env.num_envs |
| --seed | 随机种子 | 覆盖 Go2wCfgPPO.seed |
| --max_iterations | 训练总迭代次数 | 覆盖 runner.max_iterations |
| --rl_device | RL 算法设备 | 如 cuda:0 |
| --headless | 无渲染 | 训练时通常开启 |
| --resume / --load_run / --checkpoint | 断点续训 | 从历史 run 的 checkpoint 加载 |

覆盖发生在 `update_cfg_from_args(env_cfg, train_cfg, args)` 中。

---

## 三、创建环境与 Runner（TaskRegistry）

### 3.1 创建环境

- **函数**：`legged_gym/utils/task_registry.py: make_env(name, args=None, env_cfg=None)`
- **调用时机**：train.py 开头
- **做什么**：根据 name 取 Go2WEnv 与 Go2wCfg → 用 args 覆盖部分 cfg → 解析 sim 参数与设备 → 实例化 Go2WEnv(cfg, sim_params, sim_device, headless, ...)
- **关键参数**：name 决定任务；args.sim_device / physics_engine / headless 控制仿真设备与渲染

### 3.2 创建 Runner

- **函数**：`make_alg_runner(env, name=None, args=None, train_cfg=None, log_root="default")`
- **做什么**：根据 Go2wCfgPPO.runner_class_name 实例化 DWQOnPolicyRunner；若 resume 则加载模型
- **关键参数**：env 为环境实例；train_cfg 含 runner/algorithm/policy；log_dir 为日志与模型保存路径；args.rl_device 为训练设备

---

## 四、训练循环（DWQOnPolicyRunner）

### 4.1 Runner 初始化

- **函数**：`rsl_rl/rsl_rl/runners/dwq_on_policy_runner.py: DWQOnPolicyRunner.__init__(env, train_cfg, log_dir=None, collect_dir=None, device='cpu')`
- **做什么**：用 train_cfg["policy"] 构建 ActorCriticDWQ；用 train_cfg["algorithm"] 构建 DWQPPO；若 using_mirror_loss 则创建 Mirror(obs/action)；调用 env.reset() 初始化环境
- **关键参数**：device 为训练设备；train_cfg["policy"] 决定网络结构；train_cfg["algorithm"] 决定 PPO 超参；log_dir 为 Tensorboard 与 checkpoint 目录

### 4.2 learn 主循环

- **函数**：`DWQOnPolicyRunner.learn(num_learning_iterations, init_at_random_ep_len=False)`
- **调用时机**：train.py 最后一步
- **流程**：
  1. 初始化存储（alg.init_storage）
  2. 取初始观测：get_observations / get_privileged_observations / get_terrain_observations
  3. 每轮迭代：rollout（act → env.step → process_env_step）→ compute_returns → update → 按 save_interval 保存 model_{it}.pt
- **关键参数**：num_learning_iterations 为总迭代次数；num_steps_per_env（来自 config）为每次 rollout 步数；save_interval 为保存间隔

---

## 五、环境交互：env.step 做了什么

### 5.1 step（基类）

- **函数**：`legged_gym/envs/base/legged_robot.py: step(self, actions)`
- **输入**：actions 形状 (num_envs, num_actions)，go2w 为 16 维
- **流程**：裁剪动作 → 循环 decimation 次：_compute_torques → 写入仿真 simulate → 刷新状态（可选更新 lag buffer）→ post_physics_step() → 返回 policy_obs, privileged_obs, terrain_obs, reward, done, extras, reset_env_ids

### 5.2 Go2w 覆盖的 post_physics_step

- **函数**：`legged_gym/envs/go2w/go2w_env.py: post_physics_step(self)`
- **作用**：go2w 的奖励、步态 phase、参考关节、地形高度等都在此步完成
- **流程**：刷新 gym tensor → 更新 base 姿态与速度 → check_termination → compute_reward → reset_idx(env_ids) → _update_stand_command / _update_platform_command / process_heading_command → compute_phase → get_Cdes → compute_ref_state → compute_observations → 更新 last_* 缓冲

---

## 六、力矩计算：_compute_torques（go2w 动作语义）

- **函数**：`Go2WEnv._compute_torques(self, actions)`
- **输入**：actions (num_envs, 16)
- **逻辑**：actions 乘 action_scale（按关节组 repeat）→ 若 add_lag 则经 lag_buffer 得到延迟动作 → 对 use_p_ctrl_dof 用位置 PD；对 use_v_ctrl_dof 用速度目标 → 最后 clip 到 torque_limits
- **相关配置**：control.control_type（P/V）；control.action_scale；domain_rand.add_lag、lag_timesteps_range

---

## 七、奖励系统：启用规则与各 reward 作用

### 7.1 启用规则

- `LeggedRobot._prepare_reward_function()` 会扫描 cfg.rewards.scales，对 scale≠0 的 key 自动加入函数 _reward_{key}。
- 在 go2w_config.py 里把某项 scale 改为 0，训练中就不会再调用对应 reward 函数。

### 7.2 当前启用的 reward 列表（key → 函数 → 作用）

**任务追踪类**

| 配置 key | 实现函数 | 作用 |
|----------|----------|------|
| tracking_lin_vel | Go2WEnv._reward_tracking_lin_vel | 追踪线速度指令（x/y） |
| tracking_lin_vel_stair | Go2WEnv._reward_tracking_lin_vel_stair | 楼梯场景线速度追踪 |
| tracking_lin_vel_walled_platform | Go2WEnv._reward_tracking_lin_vel_walled_platform | 平台场景线速度追踪 |
| tracking_ang_vel | Go2WEnv._reward_tracking_ang_vel | 追踪 yaw 角速度 |
| base_uprightness | Go2WEnv._reward_base_uprightness | 鼓励机身竖直 |

**稳定性与正则**

| 配置 key | 实现函数 | 作用 |
|----------|----------|------|
| lin_vel_z | Go2WEnv._reward_lin_vel_z | 惩罚竖直速度 |
| ang_vel_xy | Go2WEnv._reward_ang_vel_xy | 惩罚 roll/pitch 角速度 |
| orientation | Go2WEnv._reward_orientation | 惩罚姿态偏离水平 |
| base_height | Go2WEnv._reward_base_height | 底盘高度接近 base_height_target |

**关节/力矩/速度约束**

| 配置 key | 实现函数 | 作用 |
|----------|----------|------|
| torques | Go2WEnv._reward_torques | 惩罚力矩过大 |
| dof_vel | Go2WEnv._reward_dof_vel | 惩罚关节速度 |
| dof_wheel_vel | Go2WEnv._reward_dof_wheel_vel | 轮子速度惩罚 |
| dof_acc | Go2WEnv._reward_dof_acc | 关节加速度惩罚 |
| dof_acc_wheel | Go2WEnv._reward_dof_acc_wheel | 轮子加速度惩罚 |

**动作平滑**

| 配置 key | 实现函数 | 作用 |
|----------|----------|------|
| action_rate | Go2WEnv._reward_action_rate | 惩罚相邻步动作差异 |
| action_smoothness | Go2WEnv._reward_action_smoothness | 二阶平滑约束 |

**碰撞与限位**

| 配置 key | 实现函数 | 作用 |
|----------|----------|------|
| collision | Go2WEnv._reward_collision | 惩罚不该接触的部位碰撞 |
| dof_pos_limits | Go2WEnv._reward_dof_pos_limits | 关节位置越限惩罚 |
| hip_pos_limits | Go2WEnv._reward_hip_pos_limit | hip 关节位置限制 |
| joint_pos_penalty | Go2WEnv._reward_joint_pos_penalty | 偏离默认姿态惩罚 |

**速度/力矩软限制**

| 配置 key | 实现函数 | 作用 |
|----------|----------|------|
| hip_vel_limit / thigh_vel_limit / calf_vel_limit / wheel_vel_limit | Go2WEnv 对应 _reward_*_vel_limit | 超过 dof_vel_limit×soft 时惩罚 |
| hip_torque_limit / thigh_torque_limit / calf_torque_limit | LeggedRobot 基类 _reward_*_torque_limit | 超过 torque_limit×soft 时惩罚 |
| fly_no_vel | Go2WEnv._reward_fly_no_vel | 腾空时轮子速度惩罚 |

**步态/参考轨迹**

| 配置 key | 实现函数 | 作用 |
|----------|----------|------|
| feet_height_tracking_sin | Go2WEnv._reward_feet_height_tracking_sin | 按相位抬脚高度 |
| tracking_ref_dof_pos | Go2WEnv._reward_tracking_ref_dof_pos | 跟踪 ref_dof_pos |
| stand_dof_vel | Go2WEnv._reward_stand_dof_vel | 站立时惩罚关节速度 |

**其他**

| 配置 key | 实现函数 | 作用 |
|----------|----------|------|
| base_acc | LeggedRobot._reward_base_acc | 惩罚底盘线加速度 |

---

## 八、go2w_config.py 常用配置块说明

### 8.1 env.*（规模与观测）

| 参数 | 含义 | 影响 |
|------|------|------|
| num_envs | 并行环境数 | 越大吞吐越高、更吃资源 |
| actor_obs_hist_steps | actor 观测历史步数 | 越大输入维度越大、对动态更敏感 |
| num_proprio_obs | 本体观测维度 | go2w 为 55 |
| num_actions | 动作维度 | go2w 为 16 |

### 8.2 control.*（动作语义）

| 参数 | 含义 | 影响 |
|------|------|------|
| control_type | 每类关节 P/V | P 更稳，V 更灵活 |
| action_scale | 动作缩放 | 过大易抖/超限，过小跑不动 |
| decimation | 每 policy 步的仿真子步数 | 越大控制越“慢”越稳 |

### 8.3 domain_rand.* / noise.*

| 参数 | 含义 | 影响 |
|------|------|------|
| add_lag, lag_timesteps_range | 动作延迟 | 增强鲁棒性，增加学习难度 |
| add_noise, noise_level, noise_scales | 观测噪声 | 同上 |

### 8.4 rewards.*

| 参数 | 含义 | 影响 |
|------|------|------|
| scales | 各 reward 权重 | 直接决定学成什么样 |
| only_positive_rewards | 总 reward 裁到非负 | 避免早期崩 |
| tracking_sigma | 追踪误差敏感度 | 越小越苛刻 |

---

## 九、函数—参数—行为影响对照表

### 9.1 命令行/运行参数

| 参数 | 调大/开 | 调小/关 |
|------|---------|---------|
| --num_envs | 吞吐高、收敛快（墙钟），更吃资源 | 更省资源，梯度方差大 |
| --max_iterations | 训练更久 | 更早停 |
| --rl_device | 使用 GPU 加速 | 使用 CPU |

### 9.2 控制与动作

| 参数 | 调大 | 调小 |
|------|------|------|
| control.decimation | 控制更慢、更稳 | 更灵敏、易抖 |
| control.action_scale | 易抖/超限/摔 | 更稳但可能跑不动 |
| domain_rand.add_lag / lag 范围 | 更鲁棒、更难学 | 更好学、泛化差 |

### 9.3 观测与历史

| 参数 | 调大 | 调小 |
|------|------|------|
| actor_obs_hist_steps | 更懂动态、输入更大 | 更轻量、对动态不敏感 |
| noise_level / noise_scales | 更鲁棒、性能可能降 | 更好学、泛化差 |

### 9.4 奖励权重

| 类型 | 调大（更负或更正） | 调小 |
|------|---------------------|------|
| tracking_lin_vel / tracking_ang_vel | 更贴指令、可能更抖 | 更保守、可能不愿动 |
| tracking_sigma | 更宽松、更好学 | 更苛刻、追踪更准 |
| action_rate / action_smoothness | 更平滑、可能反应慢 | 更灵敏、易抖 |
| torques / dof_acc | 更省力顺滑 | 更有劲、易超限 |
| collision / *_vel_limit / *_torque_limit | 更安全、更保守 | 更敢动、易超限 |
| orientation / base_uprightness / base_height | 更稳不易翻 | 可能更激进 |
| feet_height_tracking_sin / tracking_ref_dof_pos | 更贴步态/参考 | 更自由 |

### 9.5 训练节奏

| 参数 | 调大 | 调小 |
|------|------|------|
| num_steps_per_env | 每次更新数据多、更稳 | 更新频繁、噪声大 |
| save_interval | 少存几次 | 更常存、方便回滚 |

---

## 十、推荐调参顺序与常见症状

### 10.1 推荐调参顺序

1. **先保证能跑起来**：tracking_lin_vel / tracking_ang_vel 权重足够，action_scale 不要过小，commands.ranges 合理。
2. **再稳下来**：orientation / base_uprightness / base_height；action_rate / action_smoothness；必要时略降 tracking 权重。
3. **再加约束**：collision、*_vel_limit、*_torque_limit，避免超限与碰撞。
4. **最后微调步态**：feet_height_tracking_sin、tracking_ref_dof_pos，按需要加减。

### 10.2 常见症状 → 优先改什么

| 现象 | 优先检查/调整 |
|------|----------------|
| 策略抖、动作高频 | action_rate / action_smoothness 加大（更负）；action_scale 减小；dof_acc / torques 适当加大惩罚 |
| 总摔、提前终止 | check_termination 的高度/姿态阈值；orientation / base_uprightness / base_height 权重 |
| 跑不动、不跟指令 | tracking_lin_vel / tracking_ang_vel 权重；action_scale 是否过小；commands.ranges |
| 关节/轮子经常超限 | *_vel_limit / *_torque_limit 惩罚；cfg.asset 里 dof_vel_limit、torque_limit 是否与模型一致 |

---

## 十一、文件与类速查

| 用途 | 文件/类 |
|------|----------|
| 训练入口 | legged_gym/scripts/train.py — train(args) |
| 任务注册与创建 env/runner | legged_gym/utils/task_registry.py — make_env, make_alg_runner |
| 训练循环与保存 | rsl_rl/rsl_rl/runners/dwq_on_policy_runner.py — DWQOnPolicyRunner.learn |
| 环境 step/力矩/奖励 | legged_gym/envs/base/legged_robot.py — step, post_physics_step, compute_reward, _compute_torques |
| go2w 专属逻辑 | legged_gym/envs/go2w/go2w_env.py — Go2WEnv（post_physics_step, _compute_torques, reset_idx, compute_observations 等） |
| go2w 配置 | legged_gym/envs/go2w/go2w_config.py — Go2wCfg, Go2wCfgPPO |

---

（文档结束）
