"""Imagined-state adapters for the shared reference-anchor terminations."""

from __future__ import annotations

from mjlabext.tasks.tracking.mdp import terminations as shared
from supermimic.base.semantics.termination.kernels import (
  TerminationInput,
  register_termination_kernel,
)


@register_termination_kernel("anchor_pos")
def _anchor_pos(inp: TerminationInput, *, threshold: float, **_):
  return shared.anchor_pos_normalized_error(
    inp.ref_anchor_pos, inp.root_pos, threshold
  )


@register_termination_kernel("anchor_ori")
def _anchor_ori(inp: TerminationInput, *, threshold: float, **_):
  gravity_w = inp.root_quat.new_tensor([0.0, 0.0, -1.0]).expand(
    inp.root_quat.shape[:-1] + (3,)
  )
  return shared.anchor_ori_normalized_error(
    inp.ref_anchor_quat, inp.root_quat, gravity_w, threshold
  )
