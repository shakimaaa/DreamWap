#!/usr/bin/env bash
# DreamWaq 训练启动脚本：设置 LD_LIBRARY_PATH / PYTHONPATH 后运行 train.py
# 用法: ./run_train.sh [train.py 的参数...]
# 示例: ./run_train.sh --task=x30 --num_envs=4096
#       ./run_train.sh --task=x30 --num_envs=2048 --resume

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="x30_rl"
CONDA_LIB="/home/beauhowe/miniconda3/envs/${CONDA_ENV}/lib"

# 激活 conda 环境（若已激活则跳过）
if [[ -z "${CONDA_DEFAULT_ENV}" ]] || [[ "${CONDA_DEFAULT_ENV}" != "${CONDA_ENV}" ]]; then
  if [[ -f /home/beauhowe/miniconda3/etc/profile.d/conda.sh ]]; then
    source /home/beauhowe/miniconda3/etc/profile.d/conda.sh
    conda activate "${CONDA_ENV}"
  fi
fi

# 仅对 python 进程设置 LD_LIBRARY_PATH，不 export 到当前 shell，避免 bash 加载 conda 的 libtinfo 报错
cd "${SCRIPT_DIR}"
exec env LD_LIBRARY_PATH="${CONDA_LIB}:${LD_LIBRARY_PATH:-}" PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}" python legged_gym/scripts/train.py "$@"
