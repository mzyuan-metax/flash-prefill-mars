"""Vendored minimal replacements for the two ``fla.utils`` helpers used here.

Upstream FlashPrefill imports ``autocast_custom_fwd`` and ``contiguous`` from
``fla.utils`` (the flash-linear-attention package) solely for these two small
decorators. Pulling the whole framework in as a runtime dependency is heavy
and unnecessary, so they are vendored here with equivalent semantics:

* ``autocast_custom_fwd`` -- same mapping as current flash-linear-attention:
  ``functools.partial(torch.amp.custom_fwd, device_type='cuda')``. It lets
  ``torch.autograd.Function.forward`` participate correctly in mixed-precision
  (autocast) regions.
* ``contiguous`` -- makes every tensor positional argument contiguous before
  invoking the wrapped (custom-autograd) forward.

This keeps the package self-contained and offline-friendly.
"""

import functools

import torch


def autocast_custom_fwd(fn):
    """Decorator enabling autocast handling inside a custom autograd forward."""
    return torch.amp.custom_fwd(device_type="cuda")(fn)


def contiguous(fn):
    """Make all tensor positional arguments contiguous before calling ``fn``."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        args = tuple(
            a.contiguous() if isinstance(a, torch.Tensor) else a for a in args
        )
        return fn(*args, **kwargs)

    return wrapper