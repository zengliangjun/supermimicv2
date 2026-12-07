"""Robot-agnostic event terms for SuperMimic tracking tasks."""

from __future__ import annotations

from typing import Sequence

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg


def make_events(
  cfg: ManagerBasedRlEnvCfg,
  *,
  com_body_names: Sequence[str],
  foot_geom_names: str,
) -> ManagerBasedRlEnvCfg:
  """Build the startup domain-randomization events.

  ``com_body_names`` selects the bodies whose center-of-mass offset is
  randomized; ``foot_geom_names`` selects the foot collision geoms whose friction
  is randomized. External pushes are omitted so the world-model rollout stays on
  the simulated robot only.
  """
  cfg.events = {
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=tuple(com_body_names)),
        "operation": "add",
        "ranges": {
          0: (-0.025, 0.025),
          1: (-0.05, 0.05),
          2: (-0.05, 0.05),
        },
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.01, 0.01),
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=foot_geom_names),
        "operation": "abs",
        "ranges": (0.3, 1.2),
        "shared_random": True,  # All foot geoms share the same friction.
      },
    ),
  }
  return cfg
