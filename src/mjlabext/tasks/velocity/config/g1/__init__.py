from mjlab.rl import RslRlBaseRunnerCfg
from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import (
  unitree_g1_flat_env_cfg,
  unitree_g1_rough_env_cfg,
)

FLAT_TASK_ID = "Unitree-G1-Flat"
ROUGH_TASK_ID = "Unitree-G1-Rough"
VELOCITY_TASK_IDS = (FLAT_TASK_ID, ROUGH_TASK_ID)

# mjlab's registry requires an RL config. SuperMimic resolves its actual runner
# preset separately in supermimic.config.g1, keeping this package env-only.
register_mjlab_task(
  task_id=ROUGH_TASK_ID,
  env_cfg=unitree_g1_rough_env_cfg(),
  play_env_cfg=unitree_g1_rough_env_cfg(play=True),
  rl_cfg=RslRlBaseRunnerCfg(),
)

register_mjlab_task(
  task_id=FLAT_TASK_ID,
  env_cfg=unitree_g1_flat_env_cfg(),
  play_env_cfg=unitree_g1_flat_env_cfg(play=True),
  rl_cfg=RslRlBaseRunnerCfg(),
)
