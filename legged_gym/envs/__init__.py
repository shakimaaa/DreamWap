

import os

from legged_gym.utils.task_registry import task_registry
from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

from .base.legged_robot import LeggedRobot

from .x30.x30_config import X30Cfg, X30CfgPPO
from .x30.x30_env import X30Env
from .lr.lr_config import LRCfg,LRCfgPPO
from .lr.lr_env import LREnv
from .p1.p1_env import P1Env
from .p1.p1_config import P1Cfg,P1CfgPPO
from .d10.d10_config import D10Cfg,D10CfgPPO
from .d10.d10_env import D10Env
from .d10_pipeline.d10_p_config import D10_pCfg,D10_pCfgPPO
from .d10_pipeline.d10_p_env import D10_pEnv
from .jy.jy_config import JYCfg,JYCfgPPO
from .jy.jy_env import JYEnv
from .m20.m20_config import M20Cfg,M20CfgPPO
from .m20.m20_env import M20Env
from .go2w.go2w_config import Go2wCfg,Go2wCfgPPO
from .go2w.go2w_env import Go2WEnv
from .m10.m10_config import M10Cfg,M10CfgPPO
from .m10.m10_env import M10Env
task_registry.register( "x30", X30Env, X30Cfg(), X30CfgPPO() )
task_registry.register( "lr", LREnv, LRCfg(), LRCfgPPO() )
task_registry.register("p1",P1Env, P1Cfg(), P1CfgPPO())
task_registry.register("d10",D10Env, D10Cfg(), D10CfgPPO())
task_registry.register("d10_p",D10_pEnv, D10_pCfg(), D10_pCfgPPO())
task_registry.register("jy",JYEnv, JYCfg(), JYCfgPPO())
task_registry.register("m20",M20Env, M20Cfg(), M20CfgPPO())
task_registry.register("go2w",Go2WEnv, Go2wCfg(), Go2wCfgPPO())
task_registry.register("m10",M10Env, M10Cfg(), M10CfgPPO())