"""Dry runs for single panel moves and smaller steps in the same direction."""

from __future__ import annotations

from dataclasses import replace

from .actions import MoveTool, Nudge, ToolPose


def _details(result):
    motion = result.motion or {}
    return {key: motion.get(key) for key in ("target", "seconds", "speed_deg_s", "margin_deg", "margin_joint")}


def _smaller(action, pose, command, size, distances, angles):
    if command == "down":
        command, size = "pitch-", None
    axis, sign = command[:-1], command[-1:]
    if sign not in ("+", "-"):
        return
    direction = 1 if sign == "+" else -1
    if isinstance(action, Nudge) and axis in ("x", "y", "z") and action.frame == "base":
        travel = direction * action.dxyz["xyz".index(axis)] * 1000
        for step in sorted(distances, reverse=True):
            if step < travel:
                delta = tuple(direction * step / 1000 if a == axis else 0.0 for a in "xyz")
                yield command, step, replace(action, dxyz=delta)
    elif isinstance(action, MoveTool) and axis in ("pitch", "yaw", "roll"):
        field = axis + "_deg"
        start = getattr(pose, field)
        travel = direction * (getattr(action, field) - start)
        if size is not None:
            travel = min(size, travel)
        for step in sorted(angles, reverse=True):
            if step < travel:
                yield command, step, replace(action, **{field: start + direction * step})


def plan(client, action, measured_pose: ToolPose, *, command, size=None, distances=(2, 5, 10, 25, 50),
         angles=(1, 5, 10, 15, 30)):
    """Check the requested action and, on rejection, find the largest smaller preset that passes."""
    result = client.check(action)
    preview = dict(ok=result.ok, message=result.message, suggestion=None, **_details(result))
    if result.status == "rejected":
        for key, step, candidate in _smaller(action, measured_pose, command, size, distances, angles):
            checked = client.check(candidate)
            if checked.ok:
                preview["suggestion"] = dict(command=key, size=step, **_details(checked))
                break
            if checked.status != "rejected":
                preview["message"] = checked.message
                break
    return preview
