"""Sensor packet and control command helpers."""

from __future__ import annotations

import os

import numpy as np


def _dump(agent, tag, **arrays):
    """Debug: save arrays to the output directory (bounded)."""
    directory = os.environ.get("LONGTAIL_LOG_DIR", "")
    count = getattr(agent, "_dumps", 0)
    if not directory or count >= 20:
        return
    try:
        agent._dumps = count + 1
        np.savez_compressed(
            os.path.join(directory, "%s_%02d_t%.1f.npz" % (tag, count, agent.last_time or 0.0)),
            position=np.asarray(agent.loc.position),
            heading=agent.loc.heading,
            **arrays,
        )
    except Exception:
        pass


def control(steer=0.0, throttle=0.0, brake=1.0, reverse=False):
    values = np.array([steer, throttle, brake], dtype=float)
    if not np.isfinite(values).all():
        values[:] = (0.0, 0.0, 1.0)
    steer, throttle, brake = np.clip(values, (-1, 0, 0), (1, 1, 1))
    if brake > 0:
        throttle = 0.0
    return dict(
        throttle=float(throttle), brake=float(brake), steer=float(steer), reverse=bool(reverse), hand_brake=False
    )


def newest(request, name):
    """Newest packet for a sensor across the current packet and history."""
    best = None
    for obs in (request, *reversed(request.get("history", ()) or ())):
        sample = (obs.get("sensors") or {}).get(name)
        if sample is None or not sample.get("valid", True):
            continue
        if best is None or float(sample["timestamp"]) > float(best["timestamp"]):
            best = sample
    return best
