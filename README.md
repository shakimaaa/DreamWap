### 安装 ###
1. 使用 Python 3.6、3.7 或 3.8（推荐 3.8）创建新的 Python 虚拟环境，例如用 conda：
    - `conda create -n x30_rl python==3.8`
    - `conda activate x30_rl`
2. 安装 PyTorch 2.1（CUDA 12.2）：
    - `pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`
3. 安装 Isaac Gym
   - 从 https://developer.nvidia.com/isaac-gym 下载并安装 Isaac Gym Preview 4
   - `cd isaacgym/python && pip install -e .`
   - 运行示例测试：`cd examples && python 1080_balls_of_solitude.py`
   - 遇到问题可查看文档：`isaacgym/docs/index.html`
4. 安装 rsl_rl（PPO 实现）
   - 克隆本仓库
   - `cd x30_train/rsl_rl && pip install -e .`
5. 安装 legged_gym
   - `cd ../ && pip install -e .`

### 代码结构 ###
1. 每个环境由环境文件（`legged_robot.py`）和配置文件（`legged_robot_config.py`）定义。配置文件中包含两个类：一个包含所有环境参数（`LeggedRobotCfg`），一个包含训练参数（`LeggedRobotCfgPPo`）。
2. 环境类和配置类均使用继承。
3. 在 `cfg` 中指定的每个非零奖励缩放会对应添加一个同名函数到奖励列表中，总奖励为这些项之和。AMP 奖励参数在 `LeggedRobotCfgPPO` 中定义，参考数据路径也在其中。
4. 任务需通过 `task_registry.register(name, EnvClass, EnvConfig, TrainConfig)` 注册，在 `envs/__init__.py` 中完成。

### 使用说明 ###
1. 训练：  
  ```python legged_gym/scripts/train.py --task=x30```
    - 无界面运行（不渲染）可加 `--headless`。
    - **注意**：为提升性能，训练开始后按 `v` 可关闭渲染，之后可随时重新打开查看进度。
    - 训练好的策略保存在 `x30_train/logs/<experiment_name>/<date_time>/<run_name>/model_<iteration>.pt`。其中 `<experiment_name>` 和 `<run_name>` 在训练配置中定义。
    - 以下命令行参数会覆盖配置文件中的设置：
     - --task TASK：任务名称。
     - --resume：从检查点恢复训练。
     - --experiment_name EXPERIMENT_NAME：要运行或加载的实验名称。
     - --run_name RUN_NAME：运行名称。
     - --load_run LOAD_RUN：resume=True 时要加载的运行名称。若为 -1 则加载最近一次运行。
     - --checkpoint CHECKPOINT：要加载的模型检查点编号。若为 -1 则加载最新检查点。
2. 运行已训练策略：  
```python legged_gym/scripts/joyplay.py --task=x30```
    - 默认加载该实验目录下最近一次运行的最新模型。
    - 可在训练配置中设置 `load_run` 和 `checkpoint` 选择其他运行或迭代次数。
3. 将 pt 模型导出为 jit 模型：
```python legged_gym/scripts/export_policy.py --task=x30```
    - 默认加载该实验目录下最近一次运行的最新模型。
    - 可在训练配置中设置 `load_run` 和 `checkpoint` 选择其他运行或迭代次数。
4. 将 jit 模型导出为 ONNX 模型：
```python legged_gym/scripts/export_onnx.py --task=x30```
    - 默认加载该实验目录下最近一次运行的最新模型。
    - 可在训练配置中设置 `load_run` 和 `checkpoint` 选择其他运行或迭代次数。

### 添加新环境 ###
基础环境 `legged_robot` 实现粗糙地形步态任务，其配置中未指定机器人资源（URDF/MJCF）和奖励缩放。

1. 在 `envs/` 下新建文件夹，添加 `'<your_env>_config.py`，从已有环境配置继承。
2. 若添加新机器人：
    - 将对应资源放到 `resourses/`。
    - 在 `cfg` 中设置资源路径，定义 body 名称、默认关节位置和 PD 增益，指定所需的 `train_cfg` 及环境名称（Python 类名）。
    - 在 `train_cfg` 中设置 `experiment_name` 和 `run_name`。
3. （如需要）在 <your_env>.py 中实现你的环境，从已有环境继承，重写所需函数和/或添加奖励函数。
4. 在 `legged_gym/envs/__init__.py` 中注册新环境。
5. 按需修改/调参你的 `cfg`、`cfg_train`。要移除某项奖励，将其 scale 设为 0。不要修改其他环境的参数。
