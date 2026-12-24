"""Explicit (forward) Euler: first order.

    y(t + dt) ~ y(t) + dt * f(t, y(t))

One slope evaluation per step. The error per step is O(dt^2); accumulated over
a fixed time span that becomes O(dt): the *global* order is 1.
"""
from __future__ import annotations

from . import base


def step(f, t, y, dt):
    return y + dt * f(t, y)


def integrate(f, t0, y0, t1, dt):
    return base.integrate(step, f, t0, y0, t1, dt)
