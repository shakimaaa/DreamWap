from legged_gym import LEGGED_GYM_ROOT_DIR
import os
from legged_gym.envs import *
from legged_gym.utils import  get_args, task_registry
from datetime import datetime
import torch

# 只认 JIT 模型文件，避免误把 config/.txt 当模型加载
JIT_EXTENSIONS = (".pt", ".pth", ".jit")

def get_load_path(root, load_run=-1, checkpoint=-1):
    try:
        runs = os.listdir(root)
        # TODO sort by date to handle change of month
        runs.sort()
        if "exported" in runs:
            runs.remove("exported")
        last_run = os.path.join(root, runs[-1])
    except:
        raise ValueError("No runs in this directory: " + root)
    if load_run == -1:
        load_run = last_run
    else:
        load_run = os.path.join(root, load_run)

    models = [f for f in os.listdir(load_run) if f.lower().endswith(JIT_EXTENSIONS)]
    if not models:
        raise FileNotFoundError(
            f"在 {load_run} 下未找到 JIT 模型文件（扩展名需为 {JIT_EXTENSIONS}）。"
            "请先运行 export_policy.py 导出 policy_dwq.jit 到 exported_policies，"
            "或将 .pt/.jit 模型放到该 run 目录下。"
        )
    models.sort(key=lambda m: "{0:0>15}".format(m))
    model = models[-1]

    load_path = os.path.join(load_run, model)
    return load_path

def export_onnx(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # load jit：优先使用 --model_file，否则从 exported_data 按 run 查找 .pt/.jit
    if getattr(args, "model_file", None):
        model_path = os.path.abspath(args.model_file)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"指定的模型文件不存在: {model_path}")
    else:
        log_root = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported_policies')
        model_path = get_load_path(log_root, load_run=args.load_run, checkpoint=args.checkpoint)
    print("Load model from:", model_path)
    jit_model = torch.jit.load(model_path)
    jit_model.eval()
    
    current_date_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    root_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', 
                            train_cfg.runner.experiment_name, 'exported_onnx',
                            current_date_time)
    os.makedirs(root_path, exist_ok=True)
    onnx_name = "phase_dwq_policy.onnx"
    path = os.path.join(root_path, onnx_name)
    # 创建模型的示例输入（根据模型需求调整大小和类型）
    example_input = torch.randn(1,env_cfg.env.num_observations)  # 假设这是适合第一个模型的输入
    # 导出模型
    torch.onnx.export(jit_model,               # JIT 模型
                    example_input,             # 模型的示例输入
                    path,                      # 模型的输出路径
                    export_params=True,        # 导出模型的参数
                    opset_version=11,          # ONNX opset 版本
                    do_constant_folding=True,  # 优化常量折叠
                    input_names=['input'],     # 输入名
                    output_names=['output'],   # 输出名
                    )
    print("Export onnx model to: ", path)

if __name__ == '__main__':
    args = get_args()
    if args.load_run == None:
        args.load_run = -1
    export_onnx(args)