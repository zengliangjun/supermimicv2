"""Running feature statistics for the AMP discriminator input.

Vendored from ``supermimic_AMP/rsl_rl/utils/utils.py`` (BSD-3-Clause, derived
from RSL-RL) so the ported discriminator normalizes its inputs the same way:
a float64 running mean/variance over raw features, then
``clip((x - mean) / sqrt(var + eps), -10, 10)``.

The accumulation stays in numpy float64 because it must match the reference
bit-for-bit; the statistics are small (195 numbers), so the host round-trip
costs nothing measurable.
"""

from __future__ import annotations

import numpy as np
import torch


class FeatureNormalizer:
  """Parallel-algorithm running mean/variance of AMP features."""

  def __init__(
    self,
    input_dim: int,
    epsilon: float = 1e-4,
    clip_obs: float = 10.0,
    device: str | torch.device | None = None,
  ) -> None:
    self.epsilon = epsilon
    self.clip_obs = clip_obs
    self.mean = np.zeros(input_dim, np.float64)
    self.var = np.ones(input_dim, np.float64)
    self.count = epsilon
    # Torch mirrors of the statistics. They are mutated in place rather than
    # rebuilt, so the compiled reward path keeps its guards: rebinding these
    # (or converting from numpy there) would re-trace the rollout every step.
    # Allocate on the compute device so ``normalize_torch`` reads them without a
    # CPU->GPU transfer — such a transfer is illegal inside a captured CUDA
    # graph (the policy learner's update) and a needless sync otherwise.
    self._mean_t = torch.zeros(input_dim, dtype=torch.float32, device=device)
    self._std_t = torch.ones(input_dim, dtype=torch.float32, device=device)

  def update(self, features: torch.Tensor) -> None:
    """Fold a ``(B, input_dim)`` feature batch into the running statistics."""
    batch = features.detach().double().cpu().numpy()
    batch_mean = np.mean(batch, axis=0)
    batch_var = np.var(batch, axis=0)
    batch_count = batch.shape[0]

    delta = batch_mean - self.mean
    tot_count = self.count + batch_count

    m_a = self.var * self.count
    m_b = batch_var * batch_count
    m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count

    self.mean = self.mean + delta * batch_count / tot_count
    self.var = m_2 / tot_count
    self.count = tot_count
    self._refresh_torch()

  def _refresh_torch(self) -> None:
    """Copy the numpy statistics into the in-place torch mirrors."""
    self._mean_t.copy_(torch.from_numpy(self.mean).float())
    self._std_t.copy_(torch.from_numpy(np.sqrt(self.var + self.epsilon)).float())

  def normalize_torch(
    self, features: torch.Tensor, device: torch.device | str
  ) -> torch.Tensor:
    """Normalize with the current statistics, clipped to ``±clip_obs``."""
    mean = self._mean_t.to(device)
    std = self._std_t.to(device)
    return torch.clamp((features - mean) / std, -self.clip_obs, self.clip_obs)

  def state_dict(self) -> dict[str, object]:
    """Statistics for a checkpoint, as tensors.

    Tensors keep ``torch.load``'s default ``weights_only=True`` working —
    pickled numpy arrays are not allowlisted and would make ``amp.pt``
    unreadable on resume.
    """
    return {
      "mean": torch.from_numpy(self.mean.copy()),
      "var": torch.from_numpy(self.var.copy()),
      "count": float(self.count),
    }

  def load_state_dict(self, state: dict[str, object]) -> None:
    """Restore statistics written by :meth:`state_dict`."""
    self.mean = torch.as_tensor(state["mean"]).double().cpu().numpy().copy()
    self.var = torch.as_tensor(state["var"]).double().cpu().numpy().copy()
    self.count = float(state["count"])
    self._refresh_torch()
