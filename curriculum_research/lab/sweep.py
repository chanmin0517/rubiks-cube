import argparse
import subprocess
import sys
from .common import ROOT, load_config, run_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--phase", choices=("train", "evaluate"), required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    for method in ("direct", "curriculum"):
        for seed in cfg["train_seeds"]:
            command = [sys.executable, "-m", f"lab.{args.phase}", "--config", args.config]
            if args.phase == "train":
                command += ["--method", method, "--seed", str(seed)]
            else:
                command += ["--checkpoint", str(run_path(cfg, method, seed) / "checkpoints/latest.pt")]
            print(subprocess.list2cmdline(command), flush=True)
            if args.execute:
                subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
