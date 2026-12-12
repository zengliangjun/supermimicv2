"""Robust ``torch.compile`` wrappers that never crash training on backend bugs.

PyTorch 2.9+/2.10 inductor can hit scheduler/fusion assertion errors on some
compute graphs (e.g. ``assert ... extra_indexing_expr`` in
``scheduler.fuse_nodes``). ``torch.compile`` is lazy, so a backend failure
surfaces at the first *call*, deep inside ``_update_from`` where it would kill
the whole run.

``compile_or_eager`` wraps the compiled callable and, on a compile/backend
error, permanently falls back to the original eager function for that instance
( logging once ). Correctness is preserved: eager is the reference
implementation. Set ``SUPERMIMIC_DISABLE_COMPILE=1`` to skip compilation
entirely ( useful when bisecting a compile bug ).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from typing import Any

import torch

_DISABLE_COMPILE = os.environ.get("SUPERMIMIC_DISABLE_COMPILE", "").lower() in (
  "1",
  "true",
  "yes",
  "on",
)

# Names for which an eager-fallback warning has already been printed (dedup).
_REPORTED: set[str] = set()


def _is_compile_error(exc: BaseException) -> bool:
  """True if ``exc`` looks like a torch.compile/inductor failure rather than a
  genuine runtime error in the user's function."""
  mod = type(exc).__module__ or ""
  if mod.startswith("torch._dynamo") or mod.startswith("torch._inductor"):
    return True
  name = type(exc).__name__
  if name in {
    "BackendCompilerFailed",
    "InductorError",
    "InternalTorchDynamoError",
    "Unsupported",
    "TorchRuntimeError",
  }:
    return True
  msg = str(exc).lower()
  return any(
    k in msg
    for k in (
      "inductor",
      "torchdynamo",
      "backend compiler",
      "mix of the legacy and new apis",
      "memory deallocation",
      "extra_indexing_expr",
      "is not able to compile",
    )
  )


def _report(name: str, exc: BaseException) -> None:
  if name in _REPORTED:
    return
  _REPORTED.add(name)
  print(
    f"[WARN][compile] torch.compile failed for {name!r}; falling back to eager. "
    f"(Set SUPERMIMIC_DISABLE_COMPILE=1 to skip compile entirely.) "
    f"{type(exc).__name__}: {str(exc)[:300]}",
    file=sys.stderr,
    flush=True,
  )


class _EagerFallback:
  """Calls the compiled function; on a compile error, permanently runs eager."""

  __slots__ = ("_fn", "_compiled", "_name", "_use_eager")

  def __init__(
    self, fn: Callable[..., Any], compiled: Callable[..., Any], name: str
  ) -> None:
    self._fn = fn
    self._compiled = compiled
    self._name = name
    self._use_eager = False

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    if self._use_eager:
      return self._fn(*args, **kwargs)
    try:
      return self._compiled(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
      if _is_compile_error(exc):
        self._use_eager = True
        _report(self._name, exc)
        return self._fn(*args, **kwargs)
      raise


def compile_or_eager(
  fn: Callable[..., Any], /, *args: Any, name: str | None = None, **kwargs: Any
) -> Callable[..., Any]:
  """Drop-in replacement for ``torch.compile`` that never raises on backend bugs.

  Passes all extra args/kwargs through to ``torch.compile`` so callers keep
  their preferred mode/options. With ``SUPERMIMIC_DISABLE_COMPILE=1``, returns
  ``fn`` untouched.
  """
  if _DISABLE_COMPILE:
    return fn
  label = name or getattr(fn, "__name__", repr(fn))
  try:
    compiled = torch.compile(fn, *args, **kwargs)
  except Exception as exc:  # noqa: BLE001
    if _is_compile_error(exc):
      _report(label, exc)
      return fn
    raise
  return _EagerFallback(fn, compiled, label)
