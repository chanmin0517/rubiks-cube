def phase_at(consumed_steps, method, cfg):
    """The stage for the NEXT action; input is cumulative consumed steps."""
    if method == "direct":
        return {"index": 1, "max_depth": cfg["direct_max_depth"], "start": 0, "end": cfg["total_steps"]}
    if method != "curriculum":
        raise ValueError(method)
    start = 0
    for i, stage in enumerate(cfg["curriculum_stages"], 1):
        end = start + stage["steps"]
        if consumed_steps < end or i == len(cfg["curriculum_stages"]):
            return {"index": i, "max_depth": stage["max_depth"], "start": start, "end": end}
        start = end
    raise AssertionError("Unreachable")


def trained_phase(consumed_steps, method, cfg):
    return phase_at(max(0, consumed_steps - 1), method, cfg)
