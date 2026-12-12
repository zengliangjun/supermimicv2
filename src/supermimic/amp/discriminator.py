"""Style discriminator for the imagined AMP reward.

Vendored from ``supermimic_AMP/rsl_rl/modules/discriminator.py`` (BSD-3-Clause,
derived from RSL-RL / Isaac Lab / Legged Lab / TienKung-Lab) without the
``rsl_rl`` dependency: only the network, the gradient penalty and the reward
formula are kept, so the ported version is numerically identical.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import autograd


class Discriminator(nn.Module):
  """MLP scoring ``[state, next_state]`` as expert-like (``+1``) or not (``-1``)."""

  def __init__(
    self,
    input_dim: int,
    amp_reward_coef: float,
    hidden_layer_sizes: Sequence[int],
    task_reward_lerp: float = 0.0,
  ) -> None:
    super().__init__()
    self.input_dim = input_dim
    self.amp_reward_coef = amp_reward_coef
    self.task_reward_lerp = task_reward_lerp

    layers: list[nn.Module] = []
    curr_in_dim = input_dim
    for hidden_dim in hidden_layer_sizes:
      layers.append(nn.Linear(curr_in_dim, hidden_dim))
      layers.append(nn.ReLU())
      curr_in_dim = hidden_dim
    self.trunk = nn.Sequential(*layers)
    self.amp_linear = nn.Linear(hidden_layer_sizes[-1], 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Discriminator logits, ``(B, 1)``."""
    return self.amp_linear(self.trunk(x))

  def compute_grad_pen(
    self,
    expert_state: torch.Tensor,
    expert_next_state: torch.Tensor,
    lambda_: float = 10.0,
  ) -> torch.Tensor:
    """Gradient penalty pulling the expert-input gradient norm toward zero."""
    expert_data = torch.cat([expert_state, expert_next_state], dim=-1)
    expert_data.requires_grad = True

    disc = self.amp_linear(self.trunk(expert_data))
    ones = torch.ones(disc.size(), device=disc.device)
    grad = autograd.grad(
      outputs=disc,
      inputs=expert_data,
      grad_outputs=ones,
      create_graph=True,
      retain_graph=True,
      only_inputs=True,
    )[0]

    return lambda_ * (grad.norm(2, dim=1) - 0).pow(2).mean()

  def predict_style_reward(
    self,
    state: torch.Tensor,
    next_state: torch.Tensor,
    normalizer: object | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Style reward of a feature pair, plus the raw discriminator output.

    Runs under ``no_grad`` in eval mode: the style term is a constant with
    respect to the policy, so it must not backpropagate into the discriminator
    through the imagined rollout. Blending with the (differentiable) task
    reward is the caller's job.
    """
    with torch.no_grad():
      self.eval()
      if normalizer is not None:
        state = normalizer.normalize_torch(state, state.device)
        next_state = normalizer.normalize_torch(next_state, next_state.device)

      d = self(torch.cat([state, next_state], dim=-1))
      style = self.amp_reward_coef * torch.clamp(
        1 - (1 / 4) * torch.square(d - 1), min=0
      )
      self.train()

    return style.squeeze(-1), d
