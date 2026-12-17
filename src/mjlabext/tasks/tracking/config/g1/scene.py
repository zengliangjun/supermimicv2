"""Scene and viewer configuration for the SuperMimic G1 tracking task."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.viewer import ViewerConfig

from mjlabext.assets.robots.g1.constants import ROOT_BODY, VIEWER_BODY, get_robot_cfg


def make_scene(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Attach the G1 robot, self-collision sensor, and viewer target to the scene."""
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=ROOT_BODY, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=ROOT_BODY, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  cfg.scene.entities = {"robot": get_robot_cfg()}
  cfg.scene.sensors = (self_collision_cfg,)

  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name=VIEWER_BODY,
    distance=2.8,
    fovy=55.0,
    elevation=-5.0,
    azimuth=120.0,
  )
  return cfg
