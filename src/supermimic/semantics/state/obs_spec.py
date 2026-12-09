"""Observation contract: the proprio vector the actor consumes.

The policy never sees the world model's internal representation directly in
``proprio`` mode. It sees the same sensor layout the real robot reports —
``[projected_gravity, base_ang_vel, joint_pos, joint_vel, actions]`` — whether
that vector came from the simulation, from a predicted state, or from the
history ring. Keeping the layout and the noise model here means the training
env, the imagination rollouts and the deployment export share one definition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from supermimic.semantics.command.goal_spec import actor_goal_dim

if TYPE_CHECKING:
  from supermimic.semantics.state.state_space import StateSpace

PROPRIO_TERM_ORDER: tuple[str, ...] = (
  "projected_gravity",
  "base_ang_vel",
  "joint_pos",
  "joint_vel",
  "actions",
)
"""The default actor sensor layout (term names, in concatenation order).

The task's actor obs group is the source of truth; this is the fallback used
before the representation is bound to an env.
"""

PROPRIO_WM_TERM_ORDER: tuple[str, ...] = tuple(
  n for n in PROPRIO_TERM_ORDER if n != "actions"
)
"""State-derived terms (all but ``actions``, which the caller appends)."""

_TERM_WIDTH = {
  "projected_gravity": lambda n, a: 3,
  "base_ang_vel": lambda n, a: 3,
  "joint_pos": lambda n, a: n,
  "joint_vel": lambda n, a: n,
  "actions": lambda n, a: a,
}


def term_width(name: str, num_joints: int, num_actions: int) -> int:
  """Intrinsic width of a named proprio term."""
  return _TERM_WIDTH[name](num_joints, num_actions)


def proprio_term_widths(
  num_joints: int,
  num_actions: int,
  names: tuple[str, ...] = PROPRIO_TERM_ORDER,
) -> list[int]:
  """Widths of the named proprio terms, in the given order."""
  return [term_width(n, num_joints, num_actions) for n in names]


def term_major_to_temporal(
  flat: torch.Tensor, term_widths: list[int], history_length: int
) -> torch.Tensor:
  """Convert mjlab's term-major flat obs to a ``(B, H, sum(w_i))`` frame-major window.

  Input layout ``[term0_t0..tH-1, term1_t0..tH-1, ...]`` is what the deployed
  actor obs group emits; the decoder consumes frame-major. Applied at the ONNX
  export boundary so deploy and training see the same window.
  """
  parts = []
  off = 0
  for w in term_widths:
    chunk = flat[..., off : off + history_length * w]
    parts.append(chunk.unflatten(-1, (history_length, w)))
    off += history_length * w
  return torch.cat(parts, dim=-1)


def proprio_obs_dim(
  num_joints: int,
  num_actions: int,
  names: tuple[str, ...] = PROPRIO_TERM_ORDER,
) -> int:
  """Dim of the deploy-shape sensor proprio."""
  return sum(proprio_term_widths(num_joints, num_actions, names))


def proprio_noise_bounds(
  num_joints: int,
  num_actions: int,
  device: torch.device | str,
  names: tuple[str, ...] = PROPRIO_TERM_ORDER,
) -> torch.Tensor:
  """Zero per-dim noise half-widths matching the sensor proprio layout.

  The real bounds are read from the task's actor obs group in
  :func:`proprio_noise_bounds_from_cfg` (at :meth:`StateRepresentation.bind`);
  this zero default keeps the buffer shape available before binding.
  """
  widths = proprio_term_widths(num_joints, num_actions, names)
  return torch.zeros(sum(widths), device=device)


def proprio_noise_bounds_from_cfg(
  actor_group_cfg,
  names: tuple[str, ...],
  widths: list[int],
  device: torch.device | str,
) -> torch.Tensor:
  """Per-dim uniform-noise half-widths read from the task's actor obs group.

  Each term declares its noise (``noise=UniformNoiseCfg(n_min=-h, n_max=h)``) in
  the task config; this expands ``n_max`` to the term's width in the sensor
  layout. Missing terms or noise-less terms contribute zero.
  """
  terms = getattr(actor_group_cfg, "terms", {})
  parts = []
  for name, width in zip(names, widths, strict=True):
    term = terms.get(name)
    noise = getattr(term, "noise", None) if term is not None else None
    half = float(getattr(noise, "n_max", 0.0)) if noise is not None else 0.0
    parts.append(torch.full((width,), half, device=device))
  return torch.cat(parts)


def actor_obs_dim(
  rep_state_dim: int,
  num_joints: int,
  actor_obs_mode: str,
  num_actions: int,
  num_goals: int,
  history_length: int,
) -> int:
  """Dim of the actor input — ``history_length`` sensor frames (proprio or
  rep_state) cat'd with the goal."""
  sensor_or_state = (
    rep_state_dim
    if actor_obs_mode == "rep_state"
    else proprio_obs_dim(num_joints, num_actions)
  )
  return history_length * sensor_or_state + actor_goal_dim(num_goals)


def add_proprio_noise(obs: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
  """Add per-dim uniform proprio jitter — the single noise site shared by the
  synthesized sensor and the real-sim / imagination history rings."""
  return obs + ((torch.rand_like(obs) * 2 - 1) * bounds).detach()


def compute_actor_sensor(
  space: StateSpace,
  actor_obs_mode: str,
  noise_bounds: torch.Tensor,
  rep_state: torch.Tensor,
  sim_ctx: torch.Tensor,
  aux_state: torch.Tensor | None = None,
  joint_state: torch.Tensor | None = None,
  last_action: torch.Tensor | None = None,
  sim_actor_obs: torch.Tensor | None = None,
  noisy: bool = False,
  term_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """Sensor-or-state half of the actor input (no goal).

  Returns ``rep_state`` in rep_state mode. In proprio mode, returns
  ``sim_actor_obs`` if provided (mjlab's ``obs["actor"]``) else
  synthesizes via ``space.compute_wm_obs`` (in ``term_names`` order, with the
  action term appended); ``noisy=True`` adds per-dim uniform jitter scaled by
  the precomputed ``noise_bounds``. ``aux_state``, ``joint_state`` and
  ``last_action`` are required only when synthesizing (proprio mode with no
  ``sim_actor_obs``).
  """
  if actor_obs_mode == "rep_state":
    return rep_state
  if sim_actor_obs is not None:
    obs = sim_actor_obs
  else:
    if aux_state is None or joint_state is None or last_action is None:
      raise ValueError(
        "aux_state, joint_state and last_action are required to synthesize "
        "proprio obs (no sim_actor_obs provided)"
      )
    obs = space.compute_wm_obs(
      rep_state, aux_state, joint_state, sim_ctx, term_names=term_names
    )
    obs = torch.cat([obs, last_action], dim=-1)
  if noisy:
    obs = add_proprio_noise(obs, noise_bounds)
  return obs


def build_actor_obs(
  sensor_history: torch.Tensor, actor_goal: torch.Tensor
) -> torch.Tensor:
  """Flatten the ``(B, history_length, sensor_dim)`` window and cat the goal."""
  return torch.cat([sensor_history.flatten(start_dim=1), actor_goal], dim=-1)
