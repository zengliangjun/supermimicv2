"""Task-side AMP declaration, resolved by the runner through a task-id registry.

The style reward cannot live in ``env.cfg``: the simulator has no discriminator,
so it is not a dual-state reward term. A task declares its AMP setup once at
registration time (``register_task_amp``) and the runner reads it back by task
id, the same way :mod:`supermimic.base.envs.task_repr` resolves representations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from supermimic.amp.trainer import AmpTrainerCfg


@dataclass
class AmpCfg:
  """Which bodies the discriminator scores, on which clips, and how it trains."""

  amp_body_names: Sequence[str]
  anchor_name: str
  expert_dir: str
  trainer: AmpTrainerCfg = field(default_factory=AmpTrainerCfg)


_AMP_CFGS: dict[str, AmpCfg] = {}


def register_task_amp(task_id: str, cfg: AmpCfg) -> None:
  """Declare the AMP setup an env task trains with."""
  _AMP_CFGS[task_id] = cfg


def get_task_amp(task_id: str) -> AmpCfg | None:
  """The declared AMP setup for ``task_id``, or ``None`` for a non-AMP task."""
  return _AMP_CFGS.get(task_id)
