#!/usr/bin/env python3
"""
比较 JIT (.pt) 和 ONNX 模型的输出差异
用于验证 ONNX 导出是否正确
"""

import os
import sys
import numpy as np
from pathlib import Path

# Isaac Gym 必须在 PyTorch 之前导入
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *
from legged_gym.utils import task_registry

# 现在可以安全地导入 PyTorch
import torch

# 检查 onnxruntime 是否安装
try:
    import onnxruntime as ort
except ImportError:
    print("Error: onnxruntime is not installed.")
    print("Please install it using: pip install onnxruntime")
    sys.exit(1)


def get_latest_model_paths(experiment_name="m20"):
    """获取最新的 JIT 和 ONNX 模型路径"""
    base_dir = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', experiment_name)
    
    # 获取最新的 JIT 模型
    jit_dir = os.path.join(base_dir, 'exported_policies')
    if not os.path.exists(jit_dir):
        raise FileNotFoundError(f"JIT models directory not found: {jit_dir}")
    
    jit_runs = [d for d in os.listdir(jit_dir) if os.path.isdir(os.path.join(jit_dir, d))]
    jit_runs.sort()
    latest_jit_run = jit_runs[-1]
    jit_path = os.path.join(jit_dir, latest_jit_run, 'policy_dwq.jit')
    
    # 获取最新的 ONNX 模型
    onnx_dir = os.path.join(base_dir, 'exported_onnx')
    if not os.path.exists(onnx_dir):
        raise FileNotFoundError(f"ONNX models directory not found: {onnx_dir}")
    
    onnx_runs = [d for d in os.listdir(onnx_dir) if os.path.isdir(os.path.join(onnx_dir, d))]
    onnx_runs.sort()
    latest_onnx_run = onnx_runs[-1]
    onnx_path = os.path.join(onnx_dir, latest_onnx_run, 'phase_dwq_policy.onnx')
    
    return jit_path, onnx_path, latest_jit_run, latest_onnx_run


def load_models(jit_path, onnx_path):
    """加载 JIT 和 ONNX 模型"""
    print(f"Loading JIT model from: {jit_path}")
    jit_model = torch.jit.load(jit_path)
    jit_model.eval()
    
    print(f"Loading ONNX model from: {onnx_path}")
    onnx_session = ort.InferenceSession(onnx_path)
    
    return jit_model, onnx_session


def compare_models(jit_model, onnx_session, num_observations, num_tests=10, seed=42):
    """比较两个模型的输出"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 检查 ONNX 模型的输入形状要求
    onnx_input_info = onnx_session.get_inputs()[0]
    expected_batch_size = onnx_input_info.shape[0] if onnx_input_info.shape[0] else None
    
    print(f"\n{'='*60}")
    print(f"Comparing models with {num_tests} random inputs")
    print(f"ONNX model input shape: {onnx_input_info.shape}")
    print(f"Input shape: (batch_size, {num_observations})")
    if expected_batch_size:
        print(f"Note: ONNX model expects batch_size={expected_batch_size}")
    print(f"{'='*60}\n")
    
    max_errors = []
    mean_errors = []
    max_relative_errors = []
    
    for i in range(num_tests):
        # 生成随机输入
        # ONNX 模型通常期望固定的批次大小（通常是1），所以我们也用批次大小为1
        # 如果需要测试不同批次大小，可以修改这里
        batch_size = 1  # 使用批次大小为1以匹配ONNX模型
        input_tensor = torch.randn(batch_size, num_observations)
        
        # JIT 模型推理
        with torch.no_grad():
            jit_output = jit_model(input_tensor)
        
        # ONNX 模型推理
        onnx_input = {onnx_session.get_inputs()[0].name: input_tensor.numpy()}
        onnx_output = onnx_session.run(None, onnx_input)[0]
        
        # 转换为 numpy 进行比较
        jit_output_np = jit_output.numpy()
        onnx_output_np = np.array(onnx_output)
        
        # 计算误差
        abs_error = np.abs(jit_output_np - onnx_output_np)
        max_error = np.max(abs_error)
        mean_error = np.mean(abs_error)
        
        # 计算相对误差（避免除零）
        relative_error = abs_error / (np.abs(jit_output_np) + 1e-8)
        max_relative_error = np.max(relative_error)
        
        max_errors.append(max_error)
        mean_errors.append(mean_error)
        max_relative_errors.append(max_relative_error)
        
        print(f"Test {i+1}/{num_tests} (batch_size={batch_size}):")
        print(f"  Max absolute error: {max_error:.6e}")
        print(f"  Mean absolute error: {mean_error:.6e}")
        print(f"  Max relative error: {max_relative_error:.6e}")
        print(f"  Output shape - JIT: {jit_output_np.shape}, ONNX: {onnx_output_np.shape}")
        
        # 如果误差较大，打印详细信息
        if max_error > 1e-3:
            print(f"  ⚠️  Large error detected!")
            print(f"  JIT output range: [{jit_output_np.min():.6f}, {jit_output_np.max():.6f}]")
            print(f"  ONNX output range: [{onnx_output_np.min():.6f}, {onnx_output_np.max():.6f}]")
            # 找到最大误差的位置
            max_error_idx = np.unravel_index(np.argmax(abs_error), abs_error.shape)
            print(f"  Max error at index {max_error_idx}:")
            print(f"    JIT: {jit_output_np[max_error_idx]:.6f}")
            print(f"    ONNX: {onnx_output_np[max_error_idx]:.6f}")
        print()
    
    # 统计信息
    print(f"{'='*60}")
    print("Summary Statistics:")
    print(f"{'='*60}")
    print(f"Max absolute error - Mean: {np.mean(max_errors):.6e}, Max: {np.max(max_errors):.6e}")
    print(f"Mean absolute error - Mean: {np.mean(mean_errors):.6e}, Max: {np.max(mean_errors):.6e}")
    print(f"Max relative error - Mean: {np.mean(max_relative_errors):.6e}, Max: {np.max(max_relative_errors):.6e}")
    
    # 判断是否通过
    threshold = 1e-5
    if np.max(max_errors) < threshold:
        print(f"\n✅ PASS: All errors < {threshold}")
    else:
        print(f"\n⚠️  WARNING: Some errors >= {threshold}")
    
    return max_errors, mean_errors, max_relative_errors


def main():
    # 使用 argparse 创建独立的参数解析器
    import argparse
    parser = argparse.ArgumentParser(description='Compare JIT and ONNX model outputs')
    parser.add_argument('--task', type=str, default='m20', help='Task name')
    parser.add_argument('--num_tests', type=int, default=10, help='Number of test cases')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # 解析参数，忽略未知参数（这样不会因为其他参数报错）
    args, unknown = parser.parse_known_args()
    
    # 如果有未知参数，给出提示（但不报错）
    if unknown:
        print(f"Note: Ignoring unknown arguments: {unknown}")
    
    # 获取配置
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    num_observations = env_cfg.env.num_observations
    
    print(f"Task: {args.task}")
    print(f"Number of observations: {num_observations}")
    print()
    
    # 获取模型路径
    try:
        jit_path, onnx_path, jit_run, onnx_run = get_latest_model_paths(args.task)
        print(f"JIT model run: {jit_run}")
        print(f"ONNX model run: {onnx_run}")
        print()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    # 加载模型
    try:
        jit_model, onnx_session = load_models(jit_path, onnx_path)
    except Exception as e:
        print(f"Error loading models: {e}")
        sys.exit(1)
    
    # 比较模型
    try:
        max_errors, mean_errors, max_relative_errors = compare_models(
            jit_model, onnx_session, num_observations, 
            num_tests=args.num_tests, seed=args.seed
        )
    except Exception as e:
        print(f"Error comparing models: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

