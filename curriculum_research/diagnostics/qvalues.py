import argparse
import torch
from cube_env import ACTIONS, SOLVED, Cube
from lab.common import resolve
from lab.dqn import QNetwork, encode, greedy
from .common import fresh_output, write_csv, write_json


def one_move_table(model, cfg):
    states = []
    for action in range(12):
        cube = Cube()
        cube.move(action)
        states.append(cube.state)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            qs = model(encode(states)).cpu()
        rows = []
        for scramble, state in enumerate(states):
            correct = scramble ^ 1
            chosen = greedy(model, state)
            others = torch.cat((qs[scramble, :correct], qs[scramble, correct + 1:]))
            proof = Cube()
            proof.apply((scramble, correct))
            bound_applies = cfg["step_reward"] <= 0 and cfg["success_reward"] > 0 and 0 <= cfg["gamma"] <= 1
            row = {"scramble": ACTIONS[scramble], "correct_action": ACTIONS[correct],
                   "greedy_action": ACTIONS[chosen], "correct_selected": chosen == correct,
                   "correct_inverse_really_solves": proof.state == SOLVED,
                   "q_correct": float(qs[scramble, correct]), "q_greedy": float(qs[scramble, chosen]),
                   "correct_minus_best_wrong_q": float(qs[scramble, correct] - others.max()),
                   "correct_rank": 1 + int((others > qs[scramble, correct]).sum()),
                   "exact_one_step_return": cfg["success_reward"],
                   "global_return_upper_bound": cfg["success_reward"] if bound_applies else None,
                   "wrong_action_return_upper_bound": cfg["step_reward"] + cfg["gamma"] * cfg["success_reward"] if bound_applies else None,
                   "q_greedy_above_global_bound": bool(qs[scramble, chosen] > cfg["success_reward"] + 1e-5) if bound_applies else None}
            row.update({f"Q_{name}": float(qs[scramble, i]) for i, name in enumerate(ACTIONS)})
            rows.append(row)
    finally:
        model.train(was_training)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    data = torch.load(resolve(args.checkpoint), map_location="cpu", weights_only=True)
    torch.set_num_threads(data["config"]["torch_threads"])
    if data["actions"] != list(ACTIONS):
        raise ValueError("Action ordering mismatch")
    model = QNetwork(data["config"]["hidden_sizes"])
    model.load_state_dict(data["model"])
    rows = one_move_table(model, data["config"])
    out = fresh_output(args.output, "qvalues")
    write_csv(out / "qvalues.csv", rows)
    write_json(out / "qvalues.json", rows)
    print("scramble | correct | greedy | Q(correct) | Q(greedy) | rank")
    for r in rows:
        print(f"{r['scramble']:>8} | {r['correct_action']:>7} | {r['greedy_action']:>6} | {r['q_correct']:10.5f} | {r['q_greedy']:9.5f} | {r['correct_rank']}")
    print(out)


if __name__ == "__main__":
    main()
