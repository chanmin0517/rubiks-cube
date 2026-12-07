"""Print or explicitly execute the independent depth x seed experiment matrix."""
import argparse
import subprocess
import sys
from .common import ROOT, load_config, run_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--phase", choices=("train", "evaluate"), required=True)
    parser.add_argument("--execute", action="store_true", help="without this flag, print commands only")
    args = parser.parse_args()
    cfg = load_config(args.config)
    for depth in cfg["train_max_depths"]:
        for seed in cfg["train_seeds"]:
            command = [sys.executable, "-m", f"research.{args.phase}", "--config", args.config]
            if args.phase == "train":
                command.extend(("--max-depth", str(depth), "--seed", str(seed)))
            else:
                command.extend(("--run", str(run_path(cfg, depth, seed))))
            print(subprocess.list2cmdline(command), flush=True)
            if args.execute:
                subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
