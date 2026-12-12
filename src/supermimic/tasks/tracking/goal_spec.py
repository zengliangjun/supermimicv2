"""Goal contract: what the reference motion asks the robot to reach.

A goal is split in two views over the same content:

``wm_goal``
  ``[content, rel_pos_b(3N), rel_ori_b(6N)]`` — the world model sees the full
  anchor window, including where each future anchor sits relative to the robot.
``actor_goal``
  ``[content, rel_ori_b(6N)]`` — the policy only sees orientations: absolute
  positions of a future root are not actionable without the translation itself.

``content`` is the strided joint-target window: per frame ``[joint_pos, joint_vel]``.
The layout lives here, so every site that builds a goal (WM env, task goal
extractor, viewer) produces an identical tensor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlabext.tasks.tracking.mdp.goals import (
  NUM_GOAL_FRAMES,
  assemble_anchor_window,
  motion_anchor_window,
  motion_goal_window,
)
from mjlabext.utils.compile import compile_or_eager

if TYPE_CHECKING:
  from mjlabext.tasks.tracking.mdp.commands import MotionLoader

# ---------------------------------------------------------------------------
# Goal layout constants
# ---------------------------------------------------------------------------
# wm_goal  = [content, rel_pos_b(3*N), rel_ori_b(6*N)]
# actor_goal = [content, rel_ori_b(6*N)]
# content = NUM_GOAL_FRAMES joint targets: per frame [joint_pos, joint_vel].
GOAL_REL_POS_DIM = 3 * NUM_GOAL_FRAMES  # rel_pos_b: in wm_goal only
GOAL_REL_ORI_DIM = 6 * NUM_GOAL_FRAMES  # rel_ori_b: in both wm_goal and actor_goal


def actor_goal_dim(num_goals: int) -> int:
  """Number of goal dimensions seen by the actor (wm_goal minus rel_pos_b)."""
  return num_goals - GOAL_REL_POS_DIM


def extract_actor_goal(wm_goal: torch.Tensor) -> torch.Tensor:
  """Extract actor goal from full WM goal by removing rel_pos_b dims."""
  tail = GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM
  return torch.cat([wm_goal[..., :-tail], wm_goal[..., -GOAL_REL_ORI_DIM:]], dim=-1)


def _assemble_goal(
  content: torch.Tensor,
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Assemble ``(wm_goal, actor_goal)``; only wm_goal carries the rel_pos dims."""
  rel_pos, rel_ori = assemble_anchor_window(
    root_pos, root_quat, target_pos, target_quat
  )
  wm_goal = torch.cat([content, rel_pos, rel_ori], dim=-1)
  actor_goal = torch.cat([content, rel_ori], dim=-1)
  return wm_goal, actor_goal


assemble_goal = compile_or_eager(_assemble_goal, name="assemble_goal")
"""Compiled ``(content, root_pos, root_quat, target_pos, target_quat)`` assembler."""


def compute_wm_goal(
  motion: MotionLoader,
  motion_times: torch.Tensor,
  aux_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Build ``(wm_goal, actor_goal)`` from the motion window at ``motion_times``.

  The single goal-build path shared by the WM env, the task goal extractor, and
  the viewer so every site produces an identical layout.
  """
  content = motion_goal_window(motion, motion_times)
  target_pos, target_quat = motion_anchor_window(motion, motion_times)
  root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
  return assemble_goal(content, root_pos, root_quat, target_pos, target_quat)
