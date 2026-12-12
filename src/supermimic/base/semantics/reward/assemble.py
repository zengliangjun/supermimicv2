"""Assemble the world-model reward from the task's reward config.

The task declares every reward term (name + ``weight`` + ``params``) once in
``mjlabext.tasks.tracking.config.base.rewards``. This module reads that
declaration off the real env (``env.cfg.rewards``), looks up each term's
world-model kernel by name in :mod:`.kernels`, and binds the cfg's weight and
params into a single :class:`RewardFn` callable.

Assembly happens once when :class:`~supermimic.base.envs.world_model_env.WorldModelEnv`
is constructed; the per-step path just calls the already-bound callable. There
is no second assembly in the world-model env — the task config drives it.

A kernel may be a pure function (bound with ``functools.partial``) or a class
(instantiated once at assembly time, supporting stateful term objects).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import torch

from supermimic.base.semantics.reward.base import RewardFn
from supermimic.base.semantics.reward.kernels import (
  RewardInput,
  _reanchor_targets,
  get_reward_kernel,
  has_reward_kernel,
  registered_reward_kernels,
)

if TYPE_CHECKING:
  from supermimic.base.semantics.state import StateRepresentation
  from supermimic.base.semantics.task_source import ReferenceTargets


class _AssembledReward:
  """A ``RewardFn`` built from the task's reward term declarations.

  Holds the bound (name, weight, kernel) list and the representation so the
  per-step call can derive predicted bodies and joint limits without re-reading
  the env config.
  """

  def __init__(
    self,
    terms: list[tuple[str, float, Any]],
    representation: "StateRepresentation",
  ) -> None:
    self._terms = terms
    self._representation = representation

  def __call__(
    self,
    env: Any,
    next_aux_state: torch.Tensor,
    next_rep_state: torch.Tensor,
    next_joint_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    ref: ReferenceTargets | None,
  ) -> torch.Tensor:
    rep = self._representation
    pred_pos, pred_rot_mat, pred_lin_vel, pred_ang_vel = rep.world_frame_bodies(
      next_aux_state, next_rep_state
    )
    if ref is None:
      tgt_pos = tgt_mat = None
    else:
      tgt_pos, tgt_mat = _reanchor_targets(
        ref.body_pos_w, ref.body_quat_w, next_aux_state[..., :3], next_aux_state[..., 3:7]
      )
    joint_pos, _ = next_joint_state.chunk(2, dim=-1)
    inp = RewardInput(
      pred_pos=pred_pos,
      pred_rot_mat=pred_rot_mat,
      pred_lin_vel=pred_lin_vel,
      pred_ang_vel=pred_ang_vel,
      ref_pos=None if ref is None else ref.body_pos_w,
      ref_quat=None if ref is None else ref.body_quat_w,
      ref_lin_vel=None if ref is None else ref.body_lin_vel_w,
      ref_ang_vel=None if ref is None else ref.body_ang_vel_w,
      tgt_pos=tgt_pos,
      tgt_mat=tgt_mat,
      joint_pos=joint_pos,
      action=action,
      last_action=last_action,
      soft_joint_pos_limits=rep.soft_joint_pos_limits,
      dt=float(rep.dt),
      source=env.task_source,
    )

    # Left-to-right accumulation in cfg.rewards insertion order — identical to
    # the previous tracking_reward expression, so the result is bitwise equal.
    it = iter(self._terms)
    _, weight, fn = next(it)
    total = weight * fn(inp)
    for _, weight, fn in it:
      total = total + weight * fn(inp)
    return inp.dt * total


def build_reward_fn(
  env: Any,
  representation: "StateRepresentation",
  terms: tuple[str, ...] | None = None,
) -> RewardFn:
  """Build the default WM reward by assembling the task's reward config.

  Reads ``env.cfg.rewards`` (the single source of truth for term weights and
  params), binds each term to its registered kernel, and returns a
  :class:`RewardFn`. Raises if any cfg term has no registered WM kernel — the
  dual-state contract requires every simulation term to have a WM twin.

  ``terms`` restricts assembly to an explicit subset of the cfg's term names,
  for tasks whose config mixes WM-computable terms with contact/history terms
  the world model cannot evaluate (e.g. a foot-gait reward). ``None`` keeps the
  strict all-terms contract.
  """
  reward_cfgs = getattr(env.cfg, "rewards", None)
  if not reward_cfgs:
    raise RuntimeError(
      "env.cfg.rewards is empty; cannot assemble a world-model reward. "
      "Declare reward terms in the task config first."
    )

  names = list(reward_cfgs.keys())
  if terms is not None:
    unknown = [n for n in terms if n not in reward_cfgs]
    if unknown:
      raise RuntimeError(
        f"wm_reward_terms names term(s) absent from cfg.rewards: {unknown}. "
        f"Available: {names}."
      )
    names = list(terms)
  missing = [n for n in names if not has_reward_kernel(n)]
  if missing:
    raise RuntimeError(
      "No world-model reward kernel registered for task reward term(s): "
      f"{missing}. Registered kernels: {registered_reward_kernels()}. "
      "Register one via @register_reward_kernel (in supermimic.base.semantics.reward.kernels) "
      "or drop the term from cfg.rewards."
    )

  terms: list[tuple[str, float, Any]] = []
  for name in names:
    term_cfg = reward_cfgs[name]
    params = dict(term_cfg.params) if term_cfg.params else {}
    entry = get_reward_kernel(name)
    if isinstance(entry, type):
      # Stateful term: instantiate once with the cfg params, call per step.
      bound = entry(**params)
    else:
      # Pure function: bind params, leave the input for the per-step call.
      bound = functools.partial(entry, **params)
    terms.append((name, float(term_cfg.weight), bound))

  return _AssembledReward(terms, representation)
