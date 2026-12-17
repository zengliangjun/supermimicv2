"""Unitree G1-specific names and values for SuperMimic tracking tasks."""

from __future__ import annotations

from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg

# Scene / viewer body targets.
ROOT_BODY = "pelvis"
ANCHOR_BODY = "pelvis"
COM_BODY = "torso_link"
VIEWER_BODY = "torso_link"

# Bodies tracked by the motion command, in the order they are read.
BODY_NAMES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)

AMP_BODY_NAMES = BODY_NAMES

# Foot collision geoms whose friction is randomized.
FOOT_GEOM_NAMES = r"^(left|right)_foot[1-7]_collision$"

# Per-joint action scale.
ACTION_SCALE = G1_ACTION_SCALE


def get_robot_cfg():
  """Return a fresh G1 robot entity config."""
  return get_g1_robot_cfg()
