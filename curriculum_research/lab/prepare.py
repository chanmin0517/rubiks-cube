"""Unique fixed test/development cases. No policy or training is involved."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path
from cube_env import ACTIONS, SOLVED, Cube
from .common import (PROTOCOL, digest, environment_hash, load_config, seed_for,
                     suite_path, write_json)
from .environment import transition, valid_scramble


def generation_spec(cfg, split):
    return {"split": split, "seed": cfg["eval_seed"] if split == "test" else cfg["development_seed"],
            "target": cfg["eval_cases_per_depth"] if split == "test" else cfg["development_cases_per_depth"],
            **{key: cfg[key] for key in ("eval_max_depth", "enumerate_walk_depth", "walk_enumeration_cap",
                                         "unique_draw_attempts")},
            "exhaustive_max_depth": cfg["exhaustive_max_depth"] if split == "test" else 0,
            "exhaustive_state_cap": cfg["exhaustive_state_cap"]}


def check_suite_config(suite, cfg, split):
    if suite.get("generation_hash") != digest(generation_spec(cfg, split)):
        raise ValueError("Suite generation settings differ from config; prepare a new experiment directory")


def walk_states(depth, cap=100000):
    """Exhaust every legal move sequence of EXACT walk length, then deduplicate.

    Unlike BFS shells this can contain states of shorter optimal distance.
    """
    states, leaves = {}, 0

    def visit(state, path):
        nonlocal leaves
        if len(path) == depth:
            leaves += 1
            if leaves > cap:
                raise RuntimeError("Exact-walk enumeration cap exceeded")
            if state != SOLVED:
                states.setdefault(state, path)
            return
        for action in range(12):
            if path and action == (path[-1] ^ 1):
                continue
            if len(path) >= 2 and path[-1] == path[-2] == action:
                continue
            visit(transition(state, action), path + (action,))

    visit(SOLVED, ())
    return states


def bfs_shells(max_depth, cap=100000):
    visited = {SOLVED}
    frontier = [(SOLVED, ())]
    result = []
    for depth in range(1, max_depth + 1):
        next_frontier = []
        for state, path in frontier:
            for action in range(12):
                target = transition(state, action)
                if target in visited:
                    continue
                if len(visited) >= cap:
                    raise RuntimeError("BFS state cap exceeded")
                visited.add(target)
                sequence = path + (action,)
                result.append({"kind": "exhaustive", "depth": depth, "state": list(target),
                               "moves": list(sequence), "minimum_distance": depth})
                next_frontier.append((target, sequence))
        frontier = next_frontier
    return result


def build_suite(cfg, split="test"):
    if split not in ("test", "development"):
        raise ValueError(split)
    seed = cfg["eval_seed"] if split == "test" else cfg["development_seed"]
    target = cfg["eval_cases_per_depth"] if split == "test" else cfg["development_cases_per_depth"]
    records, coverage = [], {}
    for depth in range(1, cfg["eval_max_depth"] + 1):
        rng = random.Random(seed_for(seed, f"{split}_unique_depth_{depth}"))
        if depth <= cfg["enumerate_walk_depth"]:
            available = walk_states(depth, cfg["walk_enumeration_cap"])
            choices = list(available)
            rng.shuffle(choices)
            selected = {state: available[state] for state in choices[:target]}
            coverage[str(depth)] = {"complete": len(selected) == len(available),
                                    "available_unique": len(available), "actual": len(selected),
                                    "method": "exhaustive legal exact-length walks, then uniform state subsample"}
        else:
            selected = {}
            for _ in range(cfg["unique_draw_attempts"]):
                cube = Cube()
                moves = cube.scramble(depth, rng=rng)
                if not cube.is_solved():
                    selected.setdefault(cube.state, tuple(ACTIONS.index(a) for a in moves))
                if len(selected) >= target:
                    break
            if len(selected) < target:
                raise RuntimeError(f"Depth {depth}: unique target not reached. Increase attempts or use bounded enumeration; unknown coverage is not labelled complete.")
            coverage[str(depth)] = {"complete": False, "available_unique": None, "actual": len(selected),
                                    "method": "first unique states from constrained random walks"}
        for state, moves in selected.items():
            records.append({"kind": "unique_walk", "depth": depth, "state": list(state),
                            "moves": list(moves), "minimum_distance": None})
    if split == "test":
        records.extend(bfs_shells(cfg["exhaustive_max_depth"], cfg["exhaustive_state_cap"]))
    for index, row in enumerate(records):
        row["id"] = f"{split}_{index}"
    counts = dict(Counter(f"{r['kind']}:{r['depth']}" for r in records))
    return {"schema": 3, "split": split, "seed": seed, "protocol": PROTOCOL,
            "generation_hash": digest(generation_spec(cfg, split)),
            "environment_hash": environment_hash(), "eval_max_depth": cfg["eval_max_depth"],
            "requested_per_depth": target, "coverage": coverage, "counts": counts, "cases": records,
            "exhaustive_max_depth": cfg["exhaustive_max_depth"] if split == "test" else 0,
            "note": "unique within each kind/depth only; neither uniform over all cube states nor disjoint from training"}


def read_suite(path):
    suite = json.loads(Path(path).read_text(encoding="utf-8"))
    if suite.get("schema") != 3 or suite["environment_hash"] != environment_hash() or suite["protocol"] != PROTOCOL:
        raise ValueError("Evaluation suite/environment mismatch")
    seen, ids = set(), set()
    for row in suite["cases"]:
        if row["id"] in ids or row["kind"] not in ("unique_walk", "exhaustive"):
            raise ValueError("Invalid/duplicate case id")
        ids.add(row["id"])
        key = (row["kind"], row["depth"], tuple(row["state"]))
        if key in seen:
            raise ValueError("Duplicate state within depth")
        seen.add(key)
        if len(row["moves"]) != row["depth"] or not valid_scramble(row["moves"]):
            raise ValueError("Invalid scramble provenance")
        cube = Cube()
        cube.apply(row["moves"])
        if list(cube.state) != row["state"] or cube.is_solved():
            raise ValueError("Invalid evaluation state")
    counts = dict(Counter(f"{r['kind']}:{r['depth']}" for r in suite["cases"]))
    if counts != suite["counts"]:
        raise ValueError("Suite counts mismatch")
    return suite


def prepare(cfg):
    for split in ("test", "development"):
        path = suite_path(cfg, split)
        suite = build_suite(cfg, split)
        if path.exists():
            if digest(read_suite(path)) != digest(suite):
                raise FileExistsError(f"Different suite already exists: {path}. Use a new experiments_root.")
        else:
            write_json(path, suite, exclusive=True)
        print(f"{split}: {len(suite['cases'])} cases -> {path}")
    return suite_path(cfg, "test"), suite_path(cfg, "development")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    prepare(load_config(args.config))


if __name__ == "__main__":
    main()
