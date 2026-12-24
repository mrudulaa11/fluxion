"""Shared time-stepping loop used by every fixed-step method."""
from __future__ import annotations

import math

import numpy as np


def step_count(t0: float, t1: float, dt: float) -> int:
    """How many steps of size <= dt are needed to get from t0 exactly to t1."""
    if not dt > 0:
        raise ValueError("dt must be positive")
    if not t1 > t0:
        raise ValueError("t1 must be greater than t0")
    return max(1, math.ceil((t1 - t0) / dt - 1e-9))


def integrate(step, f, t0, y0, t1, dt):
    """Generator of (t, y), starting with (t0, y0).

    With a finite t1 the step size is shrunk slightly (to at most dt) so the
    run ends exactly at t1. With t1=None it runs forever with step dt, which is
    what the live streaming server will use.
    """
    if t1 is not None:
        n = step_count(t0, t1, dt)
        h = (t1 - t0) / n
    else:
        if not dt > 0:
            raise ValueError("dt must be positive")
        n, h = None, dt
    return _run(step, f, t0, np.array(y0, dtype=float), n, h, t1)


def _run(step, f, t0, y, n, h, t1):
    yield t0, y
    k = 0
    while n is None or k < n:
        y = step(f, t0 + k * h, y, h)
        k += 1
        t = t1 if (n is not None and k == n) else t0 + k * h
        yield t, y
