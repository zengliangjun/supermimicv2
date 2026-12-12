"""Local checkpoint helpers: versioned save with pruning and config persistence."""

from __future__ import annotations

import enum
import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

_CONFIG_FILENAME = "config.json"
_CHECKPOINT_DIRNAME = "checkpoints"
_VERSION_RE = re.compile(r"^v(\d+)$")

# Types already reported as downgraded, to avoid spamming the log when the same
# kind of object appears many times in a config (e.g. dozens of reward funcs).
_REPORTED_TYPES: set[type] = set()


def _report_downgrade(o: Any, note: str) -> None:
  """Log (once per type) a value that could not be stored losslessly."""
  t = type(o)
  if t in _REPORTED_TYPES:
    return
  _REPORTED_TYPES.add(t)
  preview = repr(o)
  if len(preview) > 160:
    preview = preview[:157] + "..."
  print(
    f"[WARN] config.json downgraded {note}: "
    f"type={t.__module__}.{t.__name__} value={preview}"
  )


def _json_default(o: Any) -> Any:
  """Best-effort JSON encoder for arbitrary config objects.

  The persisted env_cfg may contain functions, classes, enums, torch/numpy
  scalars, etc. (e.g. mjlab reward terms). We never want config persistence to
  crash training, so everything is reduced to a string; lossy fields are not
  needed for playback (only ``motion_file`` is read back). Lossy downgrades are
  logged (once per type) so the offending field can be located.
  """
  if isinstance(o, Path):
    return str(o)
  if isinstance(o, enum.Enum):
    return o.value
  # Functions / methods / callable instances -> qualified name (lossy).
  if callable(o) and not isinstance(o, type):
    _report_downgrade(o, "callable to qualified name")
    return (
      f"{getattr(o, '__module__', '')}."
      f"{getattr(o, '__qualname__', getattr(o, '__name__', repr(o)))}"
    )
  # Classes / types -> qualified name (lossy).
  if isinstance(o, type):
    _report_downgrade(o, "type to qualified name")
    return f"{o.__module__}.{o.__qualname__}"
  # numpy / torch scalars and arrays -> native (lossless).
  tolist = getattr(o, "tolist", None)
  if callable(tolist):
    try:
      return tolist()
    except TypeError:
      pass
  item = getattr(o, "item", None)
  if callable(item):
    try:
      return item()
    except TypeError:
      pass
  # Final fallback: never raise.
  _report_downgrade(o, "object to repr")
  try:
    return repr(o)
  except Exception:
    return f"<unserializable {type(o).__name__}>"


def save_run_config(log_dir: str | Path, env_cfg: Any, runner_cfg: Any) -> None:
  """Persist ``env_cfg`` and ``runner_cfg`` as ``<log_dir>/config.json``.

  Failures are logged but never raised: config persistence must not kill
  training (playback can fall back to an explicit ``--motion-file``).
  """
  try:
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    payload = {
      "env_cfg": asdict(env_cfg),
      "runner_cfg": asdict(runner_cfg),
      # Explicit, top-level copy so validation reads config, not a task-id guess.
      "representation": getattr(runner_cfg, "representation", None),
    }
    (log_dir / _CONFIG_FILENAME).write_text(
      json.dumps(payload, indent=2, default=_json_default)
    )
  except Exception as e:
    print(f"[WARN] Failed to write config.json: {type(e).__name__}: {e}")


def load_run_config(log_dir: str | Path) -> dict[str, Any]:
  """Load the ``config.json`` written by :func:`save_run_config`."""
  path = Path(log_dir).expanduser() / _CONFIG_FILENAME
  if not path.exists():
    raise FileNotFoundError(f"No {_CONFIG_FILENAME} found in {log_dir}")
  return json.loads(path.read_text())


def resolve_checkpoint_dir(checkpoint_dir: str | Path) -> Path:
  """Validate and return a local checkpoint directory containing model files."""
  path = Path(checkpoint_dir).expanduser()
  if not path.exists():
    raise FileNotFoundError(f"Checkpoint directory does not exist: {path}")
  return path


def _version_index(path: Path) -> int:
  m = _VERSION_RE.match(path.name)
  return int(m.group(1)) if m else 0


def _next_version(checkpoint_root: Path) -> int:
  versions = [
    _version_index(p)
    for p in checkpoint_root.iterdir()
    if p.is_dir() and _VERSION_RE.match(p.name)
  ]
  return (max(versions) + 1) if versions else 1


def log_model_artifact(
  files: list[str],
  log_dir: str | Path,
  keep_last: int = 5,
  milestone_every: int = 25,
) -> None:
  """Copy ``files`` into a new versioned checkpoint dir under ``log_dir``.

  Layout: ``<log_dir>/checkpoints/v0001/``, ``v0002/``, ... Each version holds
  copies of the files passed in. Keeps the newest ``keep_last`` versions plus
  every ``milestone_every``-th version; deletes the rest. Failures never raise
  (checkpointing must not kill training).
  """
  try:
    checkpoint_root = Path(log_dir) / _CHECKPOINT_DIRNAME
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    version = _next_version(checkpoint_root)
    version_dir = checkpoint_root / f"v{version:04d}"
    version_dir.mkdir(parents=True, exist_ok=True)
    for path in files:
      src = Path(path)
      if src.exists():
        shutil.copy2(src, version_dir / src.name)

    versions = sorted(
      (
        p
        for p in checkpoint_root.iterdir()
        if p.is_dir() and _VERSION_RE.match(p.name)
      ),
      key=_version_index,
    )
    for stale in versions[:-keep_last]:
      if _version_index(stale) % milestone_every != 0:
        shutil.rmtree(stale, ignore_errors=True)
  except Exception as e:
    print(f"[WARN] Local checkpoint log/prune failed: {type(e).__name__}: {e}")
