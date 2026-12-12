"""Task-neutral ONNX export primitives and plugin registries."""

from __future__ import annotations

import copy
import os
from collections.abc import Callable

import torch
import torch.nn as nn
from mjlab.envs import ManagerBasedRlEnv

from supermimic.base.modules import MultiEncoderAE
from supermimic.base.semantics.state import term_major_to_temporal

TaskExporter = Callable[..., str | None]
ExportHook = Callable[..., list[str]]
_TASK_EXPORTERS: dict[str, TaskExporter] = {}
_EXPORT_HOOKS: list[ExportHook] = []


def register_task_exporter(name: str) -> Callable[[TaskExporter], TaskExporter]:
  """Register the primary ONNX exporter for one actor task slot."""

  def deco(fn: TaskExporter) -> TaskExporter:
    _TASK_EXPORTERS[name] = fn
    return fn

  return deco


def register_export_hook(fn: ExportHook) -> ExportHook:
  """Register supplementary exports that may span multiple task slots."""
  _EXPORT_HOOKS.append(fn)
  return fn


def _export_onnx(
  module: nn.Module,
  sample_inputs: tuple[torch.Tensor, ...],
  input_names: list[str],
  output_names: list[str],
  path: str,
) -> None:
  # Export a CPU copy; captured training updates read the live parameters by address.
  module = copy.deepcopy(module).cpu().eval()
  torch.onnx.export(
    module,
    sample_inputs,
    path,
    export_params=True,
    opset_version=18,
    input_names=input_names,
    output_names=output_names,
    dynamic_axes={},
    dynamo=False,
  )


def export_module(
  module: nn.Module,
  sample_inputs: tuple[torch.Tensor, ...],
  input_names: list[str],
  output_names: list[str],
  path: str,
  filename: str,
) -> str:
  """Create the output directory, export one module and return its path."""
  os.makedirs(path, exist_ok=True)
  onnx_path = os.path.join(path, filename)
  _export_onnx(module, sample_inputs, input_names, output_names, onnx_path)
  return onnx_path


class SingleEncoderOnnx(nn.Module):
  """Single-task slice of the multi-encoder actor: ``cat([history, goal]) → action``.

  Bakes the chosen encoder + shared decoder + the matching normalizers into
  one ONNX-compatible module. The deploy-time latent (``tanh(enc_out)``) is
  applied here rather than read from the actor's forward
  to keep the graph closed and free of training-only branches.

  The obs part of the input is the TERM-MAJOR ``history_length``-frame stack —
  mjlab's native layout, ``[term0_t0..tH-1, term1_t0..tH-1, ...]`` — converted
  internally to the frame-major window the decoder consumes; the encoder
  consumes only the goal.
  """

  def __init__(
    self, actor: MultiEncoderAE, task_name: str, term_widths: list[int]
  ) -> None:
    super().__init__()
    self.obs_normalizer = actor.obs_normalizer
    self.goal_normalizer = actor.goal_normalizers[task_name]
    self.encoder = actor.encoders[task_name]
    self.decoder = actor.decoder
    self.history_length = actor.history_length
    self.hist_size = actor.history_length * actor.obs_dim
    self.term_widths = term_widths
    self.goal_dim = next(ts for ts in actor.task_specs if ts.name == task_name).goal_dim
    self.input_size = self.hist_size + self.goal_dim

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    history = term_major_to_temporal(
      x[..., : self.hist_size], self.term_widths, self.history_length
    )
    goal = x[..., self.hist_size :]
    history_n = self.obs_normalizer(history)
    z = torch.tanh(self.encoder(self.goal_normalizer(goal)))
    return self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))


def export_actor_as_onnx(
  actor: MultiEncoderAE,
  env: ManagerBasedRlEnv,
  path: str,
  run_name: str,
  term_widths: list[int],
) -> list[str]:
  """Export registered policies and supplementary artifacts for ``actor``."""
  written: list[str] = []
  for ts in actor.task_specs:
    fn = _TASK_EXPORTERS.get(ts.name)
    if fn is None:
      print(f"[WARN] No ONNX exporter registered for task '{ts.name}'; skipping.")
      continue
    filename = f"policy_{ts.name}.onnx"
    onnx_path = fn(actor, env, path, run_name, filename, term_widths)
    if onnx_path is not None:
      written.append(onnx_path)
  for hook in _EXPORT_HOOKS:
    written.extend(hook(actor, env, path, run_name, term_widths))
  return written
