"""Explicit user-invoked training command, delegating to the original learner."""
import argparse
from lab.common import run_path
from lab.train import train
from .common import SEEDS, config, prepare, resume_path


def execute(seed, resume=None):
    if seed not in SEEDS:
        raise ValueError('Use a predeclared seed: 22, 42, 123')
    cfg = config()
    path = resume_path(cfg, seed, resume) if resume else None
    if not resume and run_path(cfg, 'direct', seed).exists():
        raise FileExistsError('Existing Direct-4 run protected; resume it explicitly')
    prepare()
    # Engine creates a fresh paired random initialization when resume is absent.
    # It never accepts an initialization model/checkpoint argument here.
    return train(cfg, 'direct', seed, resume=path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--resume')
    args = parser.parse_args()
    execute(args.seed, args.resume)


if __name__ == '__main__':
    main()
