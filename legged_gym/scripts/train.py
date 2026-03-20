

from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from legged_gym.scripts.record_config import record_config

def train(args):
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    ppo_runner, train_cfg, log_dir = task_registry.make_alg_runner(env=env, name=args.task, args=args)
    record_config(log_root=log_dir,env_cfg = env_cfg, urdf_path=env.cfg.asset.file,name=args.task)
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)

if __name__ == '__main__':
    args = get_args()
    train(args)
