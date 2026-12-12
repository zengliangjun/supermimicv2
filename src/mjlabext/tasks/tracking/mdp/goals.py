"""Reference-motion goal windows shared by env observations and the algorithm."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import subtract_frame_transforms

from mjlabext.utils.math import quat_to_rot6d

if TYPE_CHECKING:
  from mjlabext.tasks.tracking.mdp.commands import MotionLoader

# Reference-motion frames exposed in the goal window: a strided future window of
# NUM_GOAL_FRAMES frames spaced GOAL_FRAME_STRIDE motion steps apart. Motion runs
# at the control rate (one frame per env step, ~50 Hz / 0.02 s), so stride 5
# ≈ 0.1 s spacing and a ~0.9 s lookahead with 10 frames.
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5


def goal_window_indices(
  motion: MotionLoader, motion_times: torch.Tensor
) -> torch.Tensor:
  """Clamped windowed frame indices ``[t, t+stride, ..., t+(N-1)*stride]``, ``(E, N)``.

  Future offsets are clamped to the last frame of each env's current clip so the
  window never bleeds into the next concatenated clip — matching how the env
  advances ``motion_times``.
  """
  clip = torch.searchsorted(motion.motion_ends, motion_times, right=True)
  # Past-the-end guard: searchsorted returns numel() at the final frame.
  clip = clip.clamp(max=motion.motion_ends.numel() - 1)
  last_valid = motion.motion_ends[clip] - 1
  offsets = (
    torch.arange(NUM_GOAL_FRAMES, device=motion_times.device) * GOAL_FRAME_STRIDE
  )
  return torch.minimum(motion_times[:, None] + offsets, last_valid[:, None])


def motion_goal_window(
  motion: MotionLoader, motion_times: torch.Tensor
) -> torch.Tensor:
  """Windowed joint targets as the goal content, ``(E, N * 2J)`` — per frame
  ``[joint_pos(J), joint_vel(J)]``.
  """
  idx = goal_window_indices(motion, motion_times)
  frames = torch.cat([motion.joint_pos[idx], motion.joint_vel[idx]], dim=-1)
  return frames.reshape(frames.shape[0], -1)


def motion_anchor_window(
  motion: MotionLoader, motion_times: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Motion anchor (the root) world pose ``(pos (E, N, 3), quat (E, N, 4))`` at
  the same windowed indices as :func:`motion_goal_window`.
  """
  idx = goal_window_indices(motion, motion_times)
  return motion.root_pos_w[idx], motion.root_quat_w[idx]


def assemble_anchor_window(
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-frame motion anchor expressed relative to the robot's current root.

  ``root_*``: ``(E, 3)`` / ``(E, 4)``; ``target_*``: ``(E, N, 3)`` / ``(E, N, 4)``.
  Returns flattened ``(rel_pos (E, N*3), rel_ori_rot6d (E, N*6))``. The world-frame
  origin offset cancels in the relative transform, so callers only need the root
  and target anchors expressed in a common frame.
  """
  num_envs, num_frames = target_pos.shape[:2]
  root_pos = root_pos[:, None, :].expand(num_envs, num_frames, 3).reshape(-1, 3)
  root_quat = root_quat[:, None, :].expand(num_envs, num_frames, 4).reshape(-1, 4)
  rel_pos, rel_ori_w = subtract_frame_transforms(
    root_pos, root_quat, target_pos.reshape(-1, 3), target_quat.reshape(-1, 4)
  )
  rel_pos = rel_pos.reshape(num_envs, -1)
  rel_ori = quat_to_rot6d(rel_ori_w).reshape(num_envs, -1)
  return rel_pos, rel_ori
