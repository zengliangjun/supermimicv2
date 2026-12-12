"""Commanded-velocity ONNX export plugin."""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata

from supermimic.base.modules import MultiEncoderAE
from supermimic.base.rl.runner.exporter import (
  SingleEncoderOnnx,
  export_module,
  register_task_exporter,
)


@register_task_exporter("velocity")
def _export_velocity(
  actor: MultiEncoderAE,
  env: ManagerBasedRlEnv,
  path: str,
  run_name: str,
  filename: str,
  term_widths: list[int],
) -> str:
  wrapper = SingleEncoderOnnx(actor, "velocity", term_widths)
  onnx_path = export_module(
    wrapper,
    (torch.zeros(1, wrapper.input_size),),
    ["obs"],
    ["actions"],
    path,
    filename,
  )
  metadata = get_base_metadata(env, run_name)
  actor_terms = list(metadata["observation_names"])
  metadata["observation_names"] = actor_terms + ["command"]
  metadata["command_names"] = ["twist"]
  metadata["observation_history_lengths"] = [actor.history_length] * len(
    actor_terms
  ) + [1]
  attach_metadata_to_onnx(onnx_path, metadata)
  return onnx_path
