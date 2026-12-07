"""Stationary Greedy rollouts with policy caching; every action is simulated.

No search, masks, early loop termination or extrapolated trajectories. Close
batch argmax ties are rechecked with the original scalar greedy implementation.
"""
from collections import defaultdict
import numpy as np
import torch
from cube_env import SOLVED, PERMUTATIONS
from lab.dqn import encode, greedy

PULL = np.argsort(np.asarray(PERMUTATIONS), axis=1)


class CachedPolicy:
    def __init__(self, model, batch_size=1024, backend="batch", tie_tolerance=1e-4):
        self.model, self.batch_size, self.backend = model, batch_size, backend
        self.tie_tolerance = tie_tolerance
        self.cache = {}
        self.scalar_fallbacks = 0

    @torch.inference_mode()
    def actions(self, states):
        keys = [row.tobytes() for row in states]
        missing = list(dict.fromkeys(key for key in keys if key not in self.cache))
        if self.backend == "scalar":
            for key in missing:
                self.cache[key] = greedy(self.model, np.frombuffer(key, dtype=np.uint8).copy())
        else:
            for start in range(0, len(missing), self.batch_size):
                batch_keys = missing[start:start + self.batch_size]
                data = np.frombuffer(b"".join(batch_keys), dtype=np.uint8).reshape(-1, 54).copy()
                q = self.model(encode(data)).cpu()
                if not torch.isfinite(q).all():
                    raise ValueError("Non-finite Q predictions")
                top = q.topk(2, dim=1).values
                chosen = q.argmax(1).tolist()
                for i, key in enumerate(batch_keys):
                    tolerance = self.tie_tolerance * max(1., abs(float(top[i, 0])))
                    if float(top[i, 0] - top[i, 1]) <= tolerance:
                        chosen[i] = greedy(self.model, data[i])
                        self.scalar_fallbacks += 1
                    self.cache[key] = chosen[i]
        return np.asarray([self.cache[key] for key in keys], dtype=np.int64)


def evaluate_cases(model, cases, limit=100, backend="batch", batch_size=1024):
    if not cases:
        return [], {"cached_states": 0, "scalar_fallbacks": 0}
    was_training = model.training
    model.eval()
    policy = CachedPolicy(model, batch_size, backend)
    states = np.asarray([c["state"] for c in cases], dtype=np.uint8)
    solved = np.asarray(SOLVED, dtype=np.uint8)
    if np.any(np.all(states == solved, axis=1)):
        raise ValueError("Solved starts must not be evaluated")
    count = len(cases)
    active = np.arange(count)
    histories = [set([row.tobytes()]) for row in states]
    actions = np.full((count, limit), -1, dtype=np.int8)
    repeats = np.zeros(count, dtype=np.int64)
    inverses = np.zeros(count, dtype=np.int64)
    revisits = np.zeros(count, dtype=np.int64)
    lengths = np.full(count, limit, dtype=np.int64)
    success = np.zeros(count, dtype=np.bool_)
    previous = np.full(count, -1, dtype=np.int64)
    try:
        for step in range(limit):
            selected = policy.actions(states)
            repeats[active] += (previous[active] >= 0) & (selected == previous[active])
            inverses[active] += (previous[active] >= 0) & (selected == (previous[active] ^ 1))
            previous[active] = selected
            actions[active, step] = selected
            states = np.take_along_axis(states, PULL[selected], axis=1)
            for index, row in zip(active, states):
                key = row.tobytes()
                revisits[index] += key in histories[index]
                histories[index].add(key)
            finished = np.all(states == solved, axis=1)
            success[active[finished]] = True
            lengths[active[finished]] = step + 1
            active = active[~finished]
            states = states[~finished]
            if not len(active):
                break
    finally:
        model.train(was_training)
    rows = []
    for i, case in enumerate(cases):
        n = int(lengths[i])
        rows.append({"id": case["id"], "kind": case["kind"], "depth": case["depth"],
                     "success": bool(success[i]), "solution_moves": n if success[i] else None,
                     "actions_taken": n, "state_revisits": int(revisits[i]),
                     "immediate_inverses": int(inverses[i]), "repeated_actions": int(repeats[i]),
                     "timeout": not bool(success[i]), "actions": actions[i, :n].astype(int).tolist()})
    return rows, {"backend": backend, "cached_states": len(policy.cache),
                  "scalar_fallbacks": policy.scalar_fallbacks, "batch_size": batch_size,
                  "tie_tolerance": policy.tie_tolerance, "every_action_simulated": True}


def metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["kind"], row["depth"]].append(row)
    results = []
    for (kind, depth), items in sorted(groups.items()):
        successes = [r["solution_moves"] for r in items if r["success"]]
        action_count = sum(r["actions_taken"] for r in items)
        pair_count = sum(max(0, r["actions_taken"] - 1) for r in items)
        results.append({"kind": kind, "depth": depth, "n_cases": len(items),
                        "successes": len(successes), "success_rate": len(successes) / len(items),
                        "mean_solution_moves": sum(successes) / len(successes) if successes else None,
                        "mean_actions": action_count / len(items),
                        "state_revisit_ratio": sum(r["state_revisits"] for r in items) / action_count,
                        "immediate_inverse_ratio": sum(r["immediate_inverses"] for r in items) / pair_count if pair_count else None,
                        "repeat_action_ratio": sum(r["repeated_actions"] for r in items) / pair_count if pair_count else None,
                        "timeout_rate": sum(r["timeout"] for r in items) / len(items)})
    return results
