"""Name the behavior that currently owns the vehicle."""


def mode():
    value = "active".strip().lower()
    return value if value in ("active", "shadow", "off") else "off"


def fault_instruction(task):
    return bool(task and task.get("active", True) and "pull over" in str(task.get("instruction", "")).lower())


def task_key(task):
    """Opaque identity is used only to delimit cached evidence."""
    task = task or {}
    dest = task.get("destination") or {}
    return (
        task.get("task_id"),
        task.get("type"),
        task.get("active", True),
        dest.get("id"),
        dest.get("x"),
        dest.get("y"),
        fault_instruction(task),
    )


def expert(agent):
    state = getattr(agent, "mrm_state", None) or {}
    if state.get("phase", "normal") != "normal":
        return "fault"
    if getattr(agent, "mrm_enabled", False):
        return "fault-watch"
    if getattr(agent, "behaviour", None) is not None or getattr(agent, "parking_change_pending_stop", False):
        return "parking"
    if getattr(agent, "detour", None) is not None or getattr(agent, "closure_point", None) is not None:
        return "detour"
    if (
        getattr(agent, "bay", None) is not None
        or getattr(agent, "channel", None) is not None
        or agent._meeting_active()
    ):
        return "meeting"
    if getattr(agent, "gshift", None) is not None or getattr(agent, "guide", None) is not None:
        return "construction"
    return "navigation"
