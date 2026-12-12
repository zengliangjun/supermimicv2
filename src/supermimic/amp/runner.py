"""AMP runner: motion tracking plus a learned style reward on the rollout.

Built on the tracking runner, adding two injections once the policy exists:

  * the world-model reward becomes ``(1 - lerp) * style + lerp * task``;
  * every training update also fits the discriminator on replay transitions
    against expert pairs.

The discriminator, its optimizer and the feature statistics are checkpointed
next to the world model as ``amp.pt``, so resuming an AMP run cannot silently
continue without its style term.
"""

from __future__ import annotations

from pathlib import Path

import torch

from supermimic.amp.cfg import AmpCfg, get_task_amp
from supermimic.amp.experts import load_expert_pairs
from supermimic.amp.features import AmpFeatureExtractor
from supermimic.amp.reward import AmpRewardFn
from supermimic.amp.trainer import AmpTrainer
from supermimic.base.rl.runner.supermimic_runner import SuperMimicRunner
from supermimic.base.utils.checkpoints import resolve_checkpoint_dir


class AmpRunner(SuperMimicRunner):
  """The tracking runner with an imagined discriminator style reward."""

  def _init_policy(self) -> None:
    amp_cfg = get_task_amp(self.task_id)
    if amp_cfg is None:
      raise RuntimeError(
        f"Task '{self.task_id}' declares no AMP setup; register one with "
        "supermimic.amp.cfg.register_task_amp"
      )
    # The tracking policy comes first: the style term wraps its reward fn.
    super()._init_policy()
    self._init_amp(amp_cfg)

  def _init_amp(self, amp_cfg: AmpCfg) -> None:
    """Resolve the AMP bodies, load expert clips, and wrap the reward."""
    body_names = tuple(self.task_source.body_names)
    features = AmpFeatureExtractor(
      body_names, amp_cfg.amp_body_names, amp_cfg.anchor_name, device=self.device
    )
    experts = load_expert_pairs(
      amp_cfg.expert_dir,
      body_names=self.env.unwrapped.scene["robot"].body_names,
      amp_body_names=amp_cfg.amp_body_names,
      anchor_name=amp_cfg.anchor_name,
      dt=self.env.unwrapped.step_dt,
      device=self.device,
    )
    self.amp_trainer = AmpTrainer(amp_cfg.trainer, features, experts, self.device)
    # Replace the task reward with the (style, task) blend.
    self.wm_env._reward_fn = AmpRewardFn(
      self.wm_env._reward_fn,
      features,
      self.amp_trainer.discriminator,
      self.amp_trainer.normalizer,
    )
    # The blend rescales the task ceiling; keep the reset sampler calibrated.
    self.wm_env.max_step_reward = (
      amp_cfg.trainer.task_reward_lerp * self.wm_env.max_step_reward
      + (1.0 - amp_cfg.trainer.task_reward_lerp) * amp_cfg.trainer.amp_reward_coef
    )
    print(
      f"[INFO] AMP: {len(experts)} expert clips, feature_dim={features.dim}, "
      f"coef={amp_cfg.trainer.amp_reward_coef}, "
      f"lerp={amp_cfg.trainer.task_reward_lerp}"
    )

    if self.cfg.checkpoint_dir is not None:
      self._load_amp_state(self.cfg.checkpoint_dir)

  def _load_amp_state(self, checkpoint_dir: str) -> None:
    """Resume the discriminator from the checkpoint directory."""
    path = resolve_checkpoint_dir(checkpoint_dir) / "amp.pt"
    if not path.is_file():
      raise FileNotFoundError(
        f"AMP checkpoint missing: {path}; resuming an AMP run needs the "
        "discriminator state saved alongside the world model"
      )
    self.amp_trainer.load_state_dict(torch.load(path, map_location=self.device))
    print(f"[INFO] Loaded AMP discriminator from {path}")

  def auxiliary_update(self) -> dict[str, float]:
    """One discriminator step per training update."""
    return self.amp_trainer.update(self.replay_buffer, self._representation)

  def _save_checkpoint(self, log_dir: Path) -> list[str]:
    files = super()._save_checkpoint(log_dir)
    amp_path = str(log_dir / "amp.pt")
    torch.save(self.amp_trainer.state_dict(), amp_path)
    return [*files, amp_path]
