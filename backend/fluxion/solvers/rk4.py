"""Classical Runge-Kutta, fourth order.

Four slope evaluations per step, combined with weights 1, 2, 2, 1 (over 6):

    k1 = f(t,        y)
    k2 = f(t + dt/2, y + dt/2 * k1)
    k3 = f(t + dt/2, y + dt/2 * k2)
    k4 = f(t + dt,   y + dt   * k3)
    y(t + dt) = y + dt/6 * (k1 + 2 k2 + 2 k3 + k4)

The Taylor series of this formula matches the exact solution through the dt^4
term, so the local error is O(dt^5) and the global order is 4.
"""
from __future__ import annotations

from . import base


def step(f, t, y, dt):
    k1 = f(t, y)
    k2 = f(t + dt / 2, y + dt / 2 * k1)
    k3 = f(t + dt / 2, y + dt / 2 * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(f, t0, y0, t1, dt):
    return base.integrate(step, f, t0, y0, t1, dt)
