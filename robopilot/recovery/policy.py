"""Shared policy for bounded interventions. No simulator truth is used."""


def choose(strategy, chooser, obs, alarm, history, sequence, limit, override_repeats=None):
    """override_repeats: swap a repeated motion for another one. Default on for hybrid only, so the
    qwen strategy reports the model's own choices."""
    if override_repeats is None:
        override_repeats = strategy == "hybrid"
    k = len(history)
    reason = alarm["type"]
    if k >= limit:
        return {"name": "stop", "reason": "budget_exhausted", "chooser": "budget"}
    if strategy == "fixed" or (strategy == "hybrid" and not k):
        action = (
            sequence[min(k, len(sequence) - 1)]
            if strategy == "fixed"
            else "return_home"
        )
        cmd = {"name": action, "reason": reason, "chooser": "fixed"}
    else:
        cmd = chooser.choose(obs, alarm, history, k)
        # Repeated motions after a fresh alarm previously created failure loops.
        if override_repeats and history and cmd["name"] not in ("stop", "continue"):
            last = history[-1]
            if (cmd["name"], cmd.get("params", {})) == (last["name"], last["params"]):
                substitute = (
                    "lift_open" if cmd["name"] == "return_home" else "return_home"
                )
                cmd.update(
                    requested=cmd["name"],
                    requested_params=cmd.get("params", {}),
                    name=substitute,
                    params={},
                    override="repeated_motion",
                )
    history.append(
        {"name": cmd["name"], "params": cmd.get("params", {}), "alarm": reason}
    )
    return cmd


def is_motion(e):
    return (
        e.get("type") == "recovery"
        and e["name"] not in ("continue", "stop")
        and e["t_end"] > e["t"]
    )
