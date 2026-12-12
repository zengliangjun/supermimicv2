"""AMP reward: the imagined task reward blended with a learned style reward.

The style term scores how expert-like the predicted transition looks; the task
term keeps tracking the reference motion. Only the task term is differentiable
through the world model, which is exactly what the policy learner needs — the
style term is a per-step constant.

The pre-step state is read off the env: ``WorldModelEnv._wm_step`` calls the
reward before ``step`` advances ``aux_state`` / ``rep_state``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from supermimic.amp.discriminator import Discriminator
from supermimic.amp.features import AmpFeatureExtractor
from supermimic.amp.normalizer import FeatureNormalizer
from supermimic.base.semantics.reward import RewardFn

if TYPE_CHECKING:
  from supermimic.base.envs.world_model_env import WorldModelEnv
  from supermimic.base.semantics.task_source import ReferenceTargets


class AmpRewardFn:
  """``(1 - lerp) * style + lerp * task`` for one imagined step."""

  def __init__(
    self,
    task_reward: RewardFn,
    features: AmpFeatureExtractor,
    discriminator: Discriminator,
    normalizer: FeatureNormalizer,
  ) -> None:
    self._task_reward = task_reward
    self._features = features
    self._discriminator = discriminator
    self._normalizer = normalizer
    self._lerp = discriminator.task_reward_lerp

  def __call__(
    self,
    env: "WorldModelEnv",
    next_aux_state: torch.Tensor,
    next_rep_state: torch.Tensor,
    next_joint_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    ref: ReferenceTargets | None,
  ) -> torch.Tensor:
    task_reward = self._task_reward(
      env,
      next_aux_state,
      next_rep_state,
      next_joint_state,
      action,
      last_action,
      ref,
    )

    representation = env.representation
    style, _ = self._discriminator.predict_style_reward(
      self._features.from_state(representation, env.aux_state, env.rep_state),
      self._features.from_state(representation, next_aux_state, next_rep_state),
      self._normalizer,
    )

    return (1.0 - self._lerp) * style + self._lerp * task_reward
