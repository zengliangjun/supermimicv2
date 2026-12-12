"""Discriminator training for the AMP style reward.

One update scores imagined transitions (from the replay buffer) against expert
pairs, adds the gradient penalty, and folds the raw features into the running
statistics. Mirrors ``supermimic_AMP/supermimic/mdp/amp.py::DiscriminatorUpdates``
with the discriminator and normalizer vendored into :mod:`supermimic.amp`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from supermimic.amp.discriminator import Discriminator
from supermimic.amp.experts import ExpertPairs
from supermimic.amp.features import AmpFeatureExtractor
from supermimic.amp.normalizer import FeatureNormalizer
from supermimic.base.rl.algo.learner_utils import captured_update_stream
from supermimic.base.semantics.state import StateRepresentation
from supermimic.base.storage import ReplayBuffer


@dataclass
class AmpTrainerCfg:
  """Discriminator hyperparameters, matching the AMP reference run."""

  amp_reward_coef: float = 0.1
  task_reward_lerp: float = 0.75
  disc_hidden_dims: tuple[int, ...] = (1024, 512, 256)
  learning_rate: float = 1e-5
  batch_size: int = 128
  grad_penalty_coef: float = 10.0
  trunk_weight_decay: float = 1e-3
  head_weight_decay: float = 0.1
  grad_clip: float = 1.0


class AmpTrainer:
  """Owns the discriminator, its optimizer and the feature normalizer."""

  def __init__(
    self,
    cfg: AmpTrainerCfg,
    features: AmpFeatureExtractor,
    experts: ExpertPairs,
    device: str,
  ) -> None:
    self.cfg = cfg
    self.features = features
    self.experts = experts
    self.device = device
    self.discriminator = Discriminator(
      input_dim=features.dim * 2,
      amp_reward_coef=cfg.amp_reward_coef,
      hidden_layer_sizes=cfg.disc_hidden_dims,
      task_reward_lerp=cfg.task_reward_lerp,
    ).to(device)
    self.normalizer = FeatureNormalizer(features.dim, device=device)
    self.optimizer = torch.optim.Adam(
      [
        {
          "params": self.discriminator.trunk.parameters(),
          "weight_decay": cfg.trunk_weight_decay,
        },
        {
          "params": self.discriminator.amp_linear.parameters(),
          "weight_decay": cfg.head_weight_decay,
        },
      ],
      lr=cfg.learning_rate,
    )
    self.updates = 0

  def update(
    self, replay_buffer: ReplayBuffer, representation: StateRepresentation
  ) -> dict[str, float]:
    """One discriminator step; returns the metrics the runner logs."""
    batch = self.cfg.batch_size
    window = replay_buffer.sample(2, batch)

    with torch.no_grad():
      real = self.features.from_state(
        representation, *self._split(representation, window["state"][:, 0])
      )
      next_real = self.features.from_state(
        representation, *self._split(representation, window["state"][:, 1])
      )
      expert, next_expert = self.experts.sample(batch)
      normalizer = self.normalizer
      state, next_state, expert_state, expert_next = (
        normalizer.normalize_torch(tensor, self.device)
        for tensor in (real, next_real, expert, next_expert)
      )

    with captured_update_stream(self.device):
      discriminator = self.discriminator
      discriminator.train()
      policy_score = discriminator(torch.cat((state, next_state), dim=-1))
      expert_score = discriminator(torch.cat((expert_state, expert_next), dim=-1))
      classification = 0.5 * (
        (expert_score - 1).square().mean() + (policy_score + 1).square().mean()
      )
      # The reference applies the penalty to raw (un-normalized) expert features.
      penalty = discriminator.compute_grad_pen(
        expert.detach(), next_expert.detach(), lambda_=self.cfg.grad_penalty_coef
      )

      self.optimizer.zero_grad(set_to_none=True)
      (classification + penalty).backward()
      torch.nn.utils.clip_grad_norm_(discriminator.parameters(), self.cfg.grad_clip)
      self.optimizer.step()
      self.optimizer.zero_grad(set_to_none=True)

    for features in (real, next_real, expert, next_expert):
      self.normalizer.update(features)
    self.updates += 1

    return {
      "Amp/discriminator_loss": float(classification.detach()),
      "Amp/gradient_penalty": float(penalty.detach()),
      "Amp/policy_score": float(policy_score.mean().detach()),
      "Amp/expert_score": float(expert_score.mean().detach()),
    }

  def _split(
    self, representation: StateRepresentation, full_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """``(aux_state, rep_state)`` of a stored full state."""
    return (
      representation.extract_aux_state(full_state),
      representation.represent(full_state),
    )

  def state_dict(self) -> dict[str, object]:
    """Everything needed to resume: network, statistics, optimizer, step count."""
    return {
      "discriminator": self.discriminator.state_dict(),
      "normalizer": self.normalizer.state_dict(),
      "optimizer": self.optimizer.state_dict(),
      "updates": self.updates,
    }

  def load_state_dict(self, state: dict[str, object]) -> None:
    """Restore a checkpoint written by :meth:`state_dict`."""
    self.discriminator.load_state_dict(state["discriminator"])
    self.normalizer.load_state_dict(state["normalizer"])
    self.optimizer.load_state_dict(state["optimizer"])
    self.updates = int(state["updates"])
