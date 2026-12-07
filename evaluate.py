"""Greedy evaluation on held-out scramble seeds; no exploration or updates."""
import argparse
import json
from cube_env import CubeEnv
from dqn_model import load_model, greedy_action


def evaluate(model, scramble_length=1, episodes=100, max_steps=30,
             seed=900_000, device="cpu"):
    if min(scramble_length, episodes, max_steps) < 1:
        raise ValueError("scramble_length, episodes and max_steps must be positive")
    env = CubeEnv(max_steps=max_steps)
    successes = []
    initially_solved = 0
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode,
                           options={"scramble_length": scramble_length})
        if env.is_solved():
            successes.append(0)
            initially_solved += 1
            continue
        for _ in range(max_steps):
            obs, _, terminated, truncated, _ = env.step(greedy_action(model, obs, device))
            if terminated:
                successes.append(env.steps)
            if terminated or truncated:
                break
    return {"scramble_length": scramble_length, "episodes": episodes,
            "successes": len(successes), "success_rate": len(successes) / episodes,
            "mean_steps_success": sum(successes) / len(successes) if successes else None,
            "initially_solved": initially_solved, "max_steps": max_steps, "seed": seed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/latest.pt")
    parser.add_argument("--scramble", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=900_000)
    args = parser.parse_args()
    if min(args.scramble, args.episodes, args.max_steps) < 1:
        parser.error("scramble, episodes and max-steps must be >= 1")
    import torch
    torch.set_num_threads(2)
    model, metadata = load_model(args.checkpoint)
    print(json.dumps({"checkpoint_metadata": metadata,
                      "evaluation": evaluate(model, args.scramble, args.episodes,
                                             args.max_steps, args.seed)}, indent=2))


if __name__ == "__main__":
    main()
