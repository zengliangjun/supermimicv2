"""Motion-policy and reference-replay ONNX export plugins."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.tracking.mdp import MotionCommand

from supermimic.base.modules import MultiEncoderAE
from supermimic.base.rl.runner.exporter import (
  SingleEncoderOnnx,
  export_module,
  register_export_hook,
  register_task_exporter,
)

_MOTION_OUTPUT_NAMES = [
  "actions",
  "joint_pos",
  "joint_vel",
  "body_pos_w",
  "body_quat_w",
  "body_lin_vel_w",
  "body_ang_vel_w",
]


class _MotionDeployWrapper(nn.Module):
  """Encoder slice plus motion-clip lookup tables and an optional replay goal."""

  def __init__(
    self,
    actor: MultiEncoderAE,
    env: ManagerBasedRlEnv,
    task_name: str,
    term_widths: list[int],
    command_table: torch.Tensor | None = None,
  ) -> None:
    super().__init__()
    self.actor = SingleEncoderOnnx(actor, task_name, term_widths)
    self._has_command = command_table is not None
    self.obs_input_size = (
      self.actor.hist_size if self._has_command else self.actor.input_size
    )
    if self._has_command:
      self.register_buffer("_command_table", command_table.detach().cpu())

    motion = cast(MotionCommand, env.command_manager.get_term("motion")).motion
    frames = torch.arange(motion.time_step_total, device=motion.joint_pos.device)
    body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w = motion.body_state(frames)
    self.register_buffer("_joint_pos", motion.joint_pos.detach().cpu())
    self.register_buffer("_joint_vel", motion.joint_vel.detach().cpu())
    self.register_buffer("_body_pos_w", body_pos_w.detach().cpu())
    self.register_buffer("_body_quat_w", body_quat_w.detach().cpu())
    self.register_buffer("_body_lin_vel_w", body_lin_vel_w.detach().cpu())
    self.register_buffer("_body_ang_vel_w", body_ang_vel_w.detach().cpu())
    self._time_step_total = int(self._joint_pos.shape[0])

  def forward(
    self, x: torch.Tensor, time_step: torch.Tensor
  ) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
  ]:
    t = torch.clamp(time_step.long().squeeze(-1), max=self._time_step_total - 1)
    actor_in = (
      torch.cat([x, self._command_table[t]], dim=-1) if self._has_command else x
    )
    return (
      self.actor(actor_in),
      self._joint_pos[t],
      self._joint_vel[t],
      self._body_pos_w[t],
      self._body_quat_w[t],
      self._body_lin_vel_w[t],
      self._body_ang_vel_w[t],
    )


def _tracking_metadata(env: ManagerBasedRlEnv, run_name: str) -> dict:
  metadata = get_base_metadata(env, run_name)
  motion_term = cast(MotionCommand, env.command_manager.get_term("motion"))
  metadata["anchor_body_name"] = motion_term.cfg.anchor_body_name
  metadata["body_names"] = list(motion_term.cfg.body_names)
  return metadata


def _export_motion_graph(
  wrapper: _MotionDeployWrapper,
  path: str,
  filename: str,
) -> str:
  return export_module(
    wrapper,
    (torch.zeros(1, wrapper.obs_input_size), torch.zeros(1, 1)),
    ["obs", "time_step"],
    _MOTION_OUTPUT_NAMES,
    path,
    filename,
  )


@register_task_exporter("motion")
def _export_motion(
  actor: MultiEncoderAE,
  env: ManagerBasedRlEnv,
  path: str,
  run_name: str,
  filename: str,
  term_widths: list[int],
) -> str:
  wrapper = _MotionDeployWrapper(actor, env, "motion", term_widths)
  onnx_path = _export_motion_graph(wrapper, path, filename)
  metadata = _tracking_metadata(env, run_name)
  actor_terms = list(metadata["observation_names"])
  actor_goal_names = [
    n
    for n in env.observation_manager.active_terms["goal"]
    if n != "motion_anchor_pos_b"
  ]
  metadata["observation_names"] = actor_terms + actor_goal_names
  metadata["observation_history_lengths"] = [actor.history_length] * len(
    actor_terms
  ) + [1] * len(actor_goal_names)
  attach_metadata_to_onnx(onnx_path, metadata)
  return onnx_path


@register_export_hook
def _export_reference_replays(
  actor: MultiEncoderAE,
  env: ManagerBasedRlEnv,
  path: str,
  run_name: str,
  term_widths: list[int],
) -> list[str]:
  """Export replay variants for every slot that can precompute reference goals."""
  replay_specs = [ts for ts in actor.task_specs if ts.precompute_replay_goal is not None]
  if not replay_specs or "motion" not in env.command_manager.active_terms:
    return []

  motion = cast(MotionCommand, env.command_manager.get_term("motion")).motion
  written: list[str] = []
  for task_spec in replay_specs:
    command_table = task_spec.precompute_replay_goal(motion)
    wrapper = _MotionDeployWrapper(
      actor, env, task_spec.name, term_widths, command_table
    )
    onnx_path = _export_motion_graph(
      wrapper, path, f"policy_{task_spec.name}_replay.onnx"
    )
    metadata = _tracking_metadata(env, run_name)
    metadata["observation_history_lengths"] = [actor.history_length] * len(
      metadata["observation_names"]
    )
    attach_metadata_to_onnx(onnx_path, metadata)
    written.append(onnx_path)
  return written
