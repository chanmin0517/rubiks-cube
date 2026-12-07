"""Evaluate saved Direct-4 snapshots; never initialize a training engine."""
import argparse
import gc
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from lab.common import digest, file_hash, resolve, run_path, source_hash, write_csv, write_json
from lab.dqn import QNetwork
from lab.evaluate import rollout
from checkpoint_analysis.run import parameter_hash
from checkpoint_analysis.fast_eval import evaluate_cases, metrics
from .common import SEEDS, STEPS, config, audit_baseline, checked_suite, validate_checkpoint


def measure(model, cases, limit=100, backend='scalar'):
    before = parameter_hash(model.state_dict())
    rows, info = evaluate_cases(model, cases, limit, backend)
    if before != parameter_hash(model.state_dict()):
        raise AssertionError('Evaluation changed model weights')
    return rows, info


def evaluate(output, split='development', allow_partial=False, backend='scalar'):
    cfg = config()
    audit_baseline(cfg)
    suite, suite_file, suite_sha = checked_suite(cfg, split)
    paths, missing = [], []
    for seed in SEEDS:
        for step in STEPS:
            path = run_path(cfg, 'direct', seed)/'checkpoints'/f'step_{step}.pt'
            if path.is_file():
                paths.append((seed, step, path))
            else:
                missing.append(dict(seed=seed, step=step))
    if not paths or (missing and not allow_partial):
        raise FileNotFoundError(f'{len(paths)}/30 checkpoints exist; no invented results. Missing={missing}')
    out = resolve(output)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'evaluation_manifest.json', dict(label='Direct-4', split=split,
               suite_path=str(suite_file), suite_sha256=suite_sha, config=cfg,
               config_hash=digest(cfg), missing=missing, evaluation_limit=100,
               policy='greedy, no exploration/search/masks', backend=backend,
               training_performed=False, test_use='predeclared checkpoint trajectory diagnosis, no model selection'
               if split=='test' else 'development only; allowed for model selection'))
    torch.set_num_threads(cfg['torch_threads'])
    torch.use_deterministic_algorithms(cfg['deterministic'])
    for seed, step, path in paths:
        checkpoint_sha = file_hash(path)
        data = torch.load(path, map_location='cpu', weights_only=True)
        validate_checkpoint(data, cfg, seed, step)
        model = QNetwork(cfg['hidden_sizes'])
        model.load_state_dict(data['model'])
        original_hash = parameter_hash(model.state_dict())
        del data
        rows, info = measure(model, suite['cases'], cfg['eval_max_steps'], backend)
        # Optional batching is checked against fixed scalar cases at each depth/kind.
        from lab.dqn import greedy
        counts, probes = {}, []
        for case, row in zip(suite['cases'], rows):
            key = case['kind'], case['depth']
            if counts.get(key, 0) < 2:
                counts[key] = counts.get(key, 0)+1
                reference = rollout(case['state'], lambda s: greedy(model, s), cfg['eval_max_steps'])
                if any(reference[k] != row[k] for k in ('success','solution_moves','actions_taken',
                       'state_revisits','immediate_inverses','repeated_actions','timeout','actions')):
                    raise AssertionError('Scalar trajectory cross-check failed')
                probes.append(case['id'])
        if file_hash(path) != checkpoint_sha:
            raise AssertionError('Checkpoint file changed during evaluation')
        destination = out/'models'/f'direct4_seed{seed}_step{step}'
        destination.mkdir(parents=True, exist_ok=False)
        summary = dict(label='Direct-4', method='direct', seed=seed, actual_step=step,
                       checkpoint=str(path), checkpoint_sha256=checkpoint_sha,
                       parameter_sha256=original_hash, parameter_hash_after=parameter_hash(model.state_dict()),
                       training_source_hash=source_hash(), config_hash=digest(cfg), config=cfg,
                       suite_sha256=suite_sha, split=split, eval_max_steps=cfg['eval_max_steps'],
                       trained_max_depth=4, groups=metrics(rows), evaluation_backend=info,
                       canonical_scalar_probe_ids=probes, training_performed=False)
        with gzip.open(destination/'cases.jsonl.gz', 'wt', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row)+'\n')
        np.savez_compressed(destination/'outcomes.npz', ids=np.asarray([r['id'] for r in rows]),
                            success=np.asarray([r['success'] for r in rows], dtype=np.bool_))
        write_csv(destination/'depth_metrics.csv', summary['groups'])
        write_json(destination/'summary.json', summary, exclusive=True)
        print(f'Evaluated Direct-4 seed={seed} step={step} split={split}', flush=True)
        del model, rows
        gc.collect()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', choices=('development','test'), default='development')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--backend', choices=('scalar','batch'), default='scalar')
    args = parser.parse_args()
    evaluate(args.output, args.split, args.allow_partial, args.backend)


if __name__ == '__main__':
    main()
