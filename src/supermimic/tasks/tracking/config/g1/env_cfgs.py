"""Environment configurations for the SuperMimic G1 tracking task.

Robot-agnostic term definitions live in
:mod:`supermimic.tasks.tracking.config.base`; this module wires them to the G1
robot values from :mod:`.constants` and assembles the final
``ManagerBasedRlEnvCfg``.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from supermimic.tasks.tracking.config.base.events import make_events
from supermimic.tasks.tracking.config.base.mdps import (
  make_actions,
  make_commands,
  make_curriculum,
  make_metrics,
  make_terminations,
)
from supermimic.tasks.tracking.config.base.observations import (
  _sensor_actor_group,  # noqa: F401  (re-exported for existing importers)
  make_observations,
)
from supermimic.tasks.tracking.config.base.rewards import make_rewards
from supermimic.tasks.tracking.config.g1.constants import (
  ACTION_SCALE,
  ANCHOR_BODY,
  BODY_NAMES,
  COM_BODY,
  FOOT_GEOM_NAMES,
)
from supermimic.tasks.tracking.config.g1.scene import make_scene

__all__ = ["gencoord_env_cfg", "maxcoord_env_cfg"]


def gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create generalized-coordinate world model environment configuration based on G1 tracking."""
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=1),
    sim=SimulationCfg(
      nconmax=35,
      njmax=250,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
      ),
    ),
    decimation=4,
    # Play mode runs an effectively infinite episode.
    episode_length_s=int(1e9) if play else 10.0,
  )

  make_scene(cfg)
  make_actions(cfg, scale=ACTION_SCALE)
  make_commands(cfg, body_names=BODY_NAMES, anchor_body_name=ANCHOR_BODY)
  make_observations(cfg, maxcoord=False)
  make_events(cfg, com_body_names=(COM_BODY,), foot_geom_names=FOOT_GEOM_NAMES)
  make_rewards(cfg)
  make_terminations(cfg)
  make_curriculum(cfg)
  make_metrics(cfg)

  return cfg


def maxcoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create maximal-coordinate world model environment configuration.

  Extends the base gencoord_env_cfg by replacing the full_state and goal
  observation groups with per-body maximal coordinate versions.
  """
  cfg = gencoord_env_cfg(play=play)

  # Override full state: per-body maximal coordinates
  make_observations(cfg, maxcoord=True)

  return cfg
