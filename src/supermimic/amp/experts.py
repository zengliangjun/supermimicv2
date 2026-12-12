"""Expert clips for the AMP discriminator, read from ``.npz`` motion files.

Each clip is converted to feature space once at load time, so training only
draws adjacent pairs. Layout and validation mirror
``supermimic_AMP/supermimic/mdp/amp.py::AMPFeatures.experts``: the npz files
store every robot body (``(T, 30, *)``), the feature subset is selected by
name, and the clip rate must equal the control rate exactly — a mismatched
expert file would teach the discriminator the wrong velocity scale.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from supermimic.amp.features import body_features, resolve_body_indexes

EXPERT_FIELDS = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")


class ExpertPairs:
  """Round-robin sampler over per-clip feature sequences.

  Sampling never crosses a clip boundary, so an expert pair is always two
  consecutive frames of one motion.
  """

  def __init__(self, clips: list[torch.Tensor], paths: list[str]) -> None:
    self.clips = clips
    self.paths = paths
    self.cursor = 0

  def __len__(self) -> int:
    return len(self.clips)

  def sample(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``batch`` adjacent feature pairs from the next clip in the rotation."""
    clip = self.clips[self.cursor % len(self.clips)]
    self.cursor += 1
    ids = torch.randint(len(clip) - 1, (batch,), device=clip.device)
    return clip[ids], clip[ids + 1]


def load_expert_pairs(
  directory: str | Path,
  body_names: Sequence[str],
  amp_body_names: Sequence[str],
  anchor_name: str,
  dt: float,
  device: str = "cpu",
) -> ExpertPairs:
  """Load every ``*.npz`` under ``directory`` into consecutive feature pairs.

  ``body_names`` is the full body ordering of the robot (the expert files store
  all of it); ``dt`` is the control interval the clips must match.
  """
  body_indexes, anchor_index = resolve_body_indexes(
    body_names, amp_body_names, anchor_name
  )

  clips: list[torch.Tensor] = []
  paths: list[str] = []
  for path in sorted(Path(directory).rglob("*.npz")):
    features = _clip_features(
      path, body_indexes, anchor_index, len(body_names), dt, device
    )
    clips.append(features)
    paths.append(str(path))

  if not clips:
    raise ValueError(f"No expert clips found under: {directory}")
  return ExpertPairs(clips, paths)


def _clip_features(
  path: Path,
  body_indexes: torch.Tensor,
  anchor_index: int,
  num_bodies: int,
  dt: float,
  device: str,
) -> torch.Tensor:
  """Feature sequence for one clip, validated against the control rate."""
  with np.load(path) as data:
    missing = [key for key in ("fps", *EXPERT_FIELDS) if key not in data]
    if missing:
      raise ValueError(f"Expert clip {path} is missing {missing}")
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    if abs(fps * dt - 1.0) > 1e-6:
      raise ValueError(
        f"Expert clip {path} plays at {fps} fps but the control interval is "
        f"{dt:.6f} s ({1.0 / dt:.3f} fps)"
      )
    tensors = [
      torch.as_tensor(data[key], dtype=torch.float32, device=device)
      for key in EXPERT_FIELDS
    ]

  pos, quat, lin_vel, ang_vel = tensors
  if pos.shape[1] != num_bodies:
    raise ValueError(
      f"Expert clip {path} has {pos.shape[1]} bodies, the robot has {num_bodies}"
    )
  if pos.shape[0] < 2:
    raise ValueError(f"Expert clip {path} is too short: {pos.shape[0]} frames")

  return body_features(
    pos, matrix_from_quat(quat), lin_vel, ang_vel, body_indexes, anchor_index
  )
