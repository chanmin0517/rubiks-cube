"""Build one shared, immutable evaluation suite; never loads or trains a model."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from cube_env import ACTIONS, SOLVED, Cube
from .common import (PROTOCOL, canonical, environment_hash, load_config, resolve,
                     seed_for, write_json)
from .environment import transition, valid_scramble


def enumerate_unique(max_depth, cap=100000):
    """BFS under all 12 QTM actions. Each shell has exact shortest distance.

    Paths obey scramble restrictions: a shortest path cannot have an immediate
    inverse or three identical quarter turns, since either can be shortened.
    """
    visited = {SOLVED}
    frontier = [(SOLVED, ())]
    records = []
    for depth in range(1, max_depth + 1):
        following = []
        for state, path in frontier:
            for action in range(12):
                target = transition(state, action)
                if target in visited:
                    continue
                if len(visited) >= cap:
                    raise RuntimeError(f"Exhaustive state cap {cap} exceeded; reduce depth or increase cap")
                visited.add(target)
                moves = path + (ACTIONS[action],)
                if not valid_scramble(moves):
                    raise AssertionError("A shortest path violated the scramble protocol")
                following.append((target, moves))
                records.append({"kind": "exhaustive", "depth": depth,
                                "id": f"exhaustive-d{depth}-{len(following)-1}",
                                "state": list(target), "moves": list(moves),
                                "known_min_depth": depth})
        frontier = following
    return records


def build_suite(cfg):
    records = enumerate_unique(cfg["exhaustive_max_depth"], cfg["exhaustive_state_cap"])
    shortest = {tuple(r["state"]): r["depth"] for r in records}
    rejected = {}
    for depth in range(1, cfg["eval_max_depth"] + 1):
        rng = random.Random(seed_for(cfg["eval_seed"], "evaluation-scrambles", depth))
        rejected[str(depth)] = 0
        for i in range(cfg["eval_cases_per_depth"]):
            for _ in range(cfg["reset_attempt_limit"]):
                cube = Cube()
                moves = cube.scramble(depth, rng=rng)
                if not cube.is_solved():
                    break
                rejected[str(depth)] += 1
            else:
                raise RuntimeError("Too many solved evaluation starts")
            records.append({"kind": "sampled", "depth": depth, "id": f"sampled-d{depth}-{i}",
                            "state": list(cube.state), "moves": list(moves),
                            "known_min_depth": shortest.get(cube.state)})
    counts, unique = {}, {}
    for kind in ("sampled", "exhaustive"):
        for depth in range(1, max(cfg["eval_max_depth"], cfg["exhaustive_max_depth"]) + 1):
            subset = [r for r in records if r["kind"] == kind and r["depth"] == depth]
            if subset:
                counts[f"{kind}:{depth}"] = len(subset)
                unique[f"{kind}:{depth}"] = len({tuple(r["state"]) for r in subset})
    return {"schema": 1, "protocol": PROTOCOL, "environment_hash": environment_hash(),
            "eval_seed": cfg["eval_seed"], "eval_max_depth": cfg["eval_max_depth"],
            "eval_cases_per_depth": cfg["eval_cases_per_depth"],
            "exhaustive_max_depth": cfg["exhaustive_max_depth"],
            "sampled_distribution": "independent constrained random walks with replacement, conditioned on unsolved starts",
            "exhaustive_distribution": "each unique state once, exact QTM shortest-distance shells",
            "counts": counts, "unique_counts": unique, "rejected_solved_starts": rejected,
            "cases": records}


def read_suite(path):
    suite = json.loads(Path(path).read_text(encoding="utf-8"))
    if suite.get("schema") != 1 or suite.get("protocol") != PROTOCOL or suite.get("environment_hash") != environment_hash():
        raise ValueError("Suite protocol/environment mismatch; regenerate explicitly")
    seen_ids = set()
    seen_exhaustive = set()
    for row in suite["cases"]:
        if row["id"] in seen_ids or row["kind"] not in ("sampled", "exhaustive"):
            raise ValueError("Duplicate case id or invalid kind")
        seen_ids.add(row["id"])
        if row["depth"] != len(row["moves"]) or not valid_scramble(row["moves"]):
            raise ValueError("Invalid scramble provenance")
        cube = Cube()
        cube.apply(row["moves"])
        if list(cube.state) != row["state"] or cube.is_solved():
            raise ValueError("Invalid or solved evaluation state")
        if row["kind"] == "exhaustive":
            if cube.state in seen_exhaustive or row["known_min_depth"] != row["depth"]:
                raise ValueError("Invalid exhaustive shell")
            seen_exhaustive.add(cube.state)
    counts = Counter(f"{r['kind']}:{r['depth']}" for r in suite["cases"])
    if dict(counts) != suite["counts"]:
        raise ValueError("Suite counts do not match cases")
    return suite


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    destination = resolve(cfg["suite_path"])
    suite = build_suite(cfg)
    if destination.exists():
        if canonical(read_suite(destination)) != canonical(suite):
            raise FileExistsError("Suite differs. Select a new suite_path instead of overwriting.")
        print(f"Existing identical suite retained: {destination}")
    else:
        write_json(destination, suite)
        print(f"Created suite: {destination}")
    print(json.dumps({"counts": suite["counts"], "unique_counts": suite["unique_counts"]}, indent=2))


if __name__ == "__main__":
    main()
