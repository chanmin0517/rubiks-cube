import json
from pathlib import Path
import torch
from cube_env import ACTIONS
from lab.common import (ROOT, digest, environment_hash, file_hash, load_config,
                        resolve, run_path, source_hash, suite_path, write_json)
from lab.prepare import read_suite, check_suite_config

CONFIG = Path(__file__).with_name('config.yaml')
SEEDS = (22, 42, 123)
STEPS = tuple(range(100000, 1000001, 100000))
EXPECTED_TEST = '7a517c1196d1bd83e465ccd272ef33c00285c40ce4d41ec62bdcd1c7c0588c3f'


def control_source_hash():
    folder=Path(__file__).parent
    return digest({p.name:p.read_text(encoding='utf-8') for p in sorted(folder.iterdir())
                   if p.suffix in ('.py','.yaml')})


def config():
    return load_config(CONFIG)


def check_matched(candidate, baseline):
    expected = dict(baseline, experiment='direct4_matched_control_v1',
                    experiments_root='experiments_direct4_matched', direct_max_depth=4,
                    curriculum_stages=[{'max_depth': 4, 'steps': 1000000}])
    if candidate != expected:
        raise ValueError('Direct-4 config must equal the frozen baseline except declared depth/metadata fields')
    if baseline['total_steps'] != 1000000 or baseline['train_seeds'] != list(SEEDS):
        raise ValueError('Unexpected original experiment budget/seeds')
    if resolve(candidate['experiments_root']) == resolve(baseline['experiments_root']):
        raise ValueError('Original output root must be protected')
    return [{'key': key, 'direct10': baseline[key], 'direct4': candidate[key],
             'role': 'effective Direct sampling difference' if key=='direct_max_depth'
             else 'unused by Direct; required config validator placeholder' if key=='curriculum_stages'
             else 'output/provenance metadata'}
            for key in baseline if baseline[key] != candidate[key]]


def audit_baseline(cfg=None):
    cfg = cfg or config()
    baseline = load_config()
    differences = check_matched(cfg, baseline)
    records = []
    for method in ('direct', 'curriculum'):
        for seed in SEEDS:
            path = run_path(baseline, method, seed)/'checkpoints/latest.pt'
            data = torch.load(path, map_location='cpu', weights_only=True)
            if (data['config'] != baseline or data['method'] != method or data['seed'] != seed
                or data['global_step'] != baseline['total_steps'] or data['actions'] != list(ACTIONS)
                or data['source_hash'] != source_hash() or data['environment_hash'] != environment_hash()):
                raise ValueError(f'Original checkpoint/config/source mismatch: {path}')
            records.append(dict(method=method, seed=seed, checkpoint=str(path),
                                checkpoint_sha256=file_hash(path), global_step=data['global_step'],
                                config_hash=digest(data['config']), source_hash=data['source_hash'],
                                checkpoint_keys=sorted(data)))
            del data
    return baseline, dict(config=cfg, config_hash=digest(cfg), baseline_config=baseline,
                          baseline_config_hash=digest(baseline), differences=differences,
                          control_source_hash=control_source_hash(),
                          training_source_hash=source_hash(), environment_hash=environment_hash(),
                          original_checkpoints=records, training_executed=False)


def checked_suite(cfg, split):
    baseline = load_config()
    check_matched(cfg, baseline)
    original, copied = suite_path(baseline, split), suite_path(cfg, split)
    original_sha = file_hash(original)
    if split=='test' and original_sha != EXPECTED_TEST:
        raise ValueError('The original final test suite differs from the recorded study')
    if file_hash(copied) != original_sha:
        raise ValueError('Direct-4 must use byte-identical original evaluation cases')
    suite = read_suite(copied)
    check_suite_config(suite, cfg, split)
    seed = cfg['eval_seed'] if split=='test' else cfg['development_seed']
    if suite['split'] != split or suite['seed'] != seed:
        raise ValueError('Wrong evaluation split/seed')
    return suite, copied, original_sha


def prepare():
    cfg = config()
    baseline, report = audit_baseline(cfg)
    root = resolve(cfg['experiments_root'])
    # Only a new root or a previously prepared root belongs to this experiment.
    manifest = root/'direct4_control_manifest.json'
    if root.exists() and not manifest.is_file():
        raise FileExistsError('Output root exists without a Direct-4 ownership manifest')
    if manifest.exists():
        prior = json.loads(manifest.read_text(encoding='utf-8'))
        for key in ('config_hash', 'baseline_config_hash', 'training_source_hash', 'environment_hash', 'control_source_hash'):
            if prior[key] != report[key]:
                raise ValueError('Prepared experiment changed; do not replace prior provenance')
    else:
        root.mkdir(parents=True, exist_ok=False)
        # Claim the new root before copying suites; retries never replace a different suite.
        write_json(manifest, report, exclusive=True)
    suites = []
    for split in ('development', 'test'):
        original, destination = suite_path(baseline, split), suite_path(cfg, split)
        content = original.read_bytes()
        if destination.exists():
            if destination.read_bytes() != content:
                raise FileExistsError('Existing copied suite differs; never regenerate/overwrite')
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as handle:
                handle.write(content)
        suite, path, sha = checked_suite(cfg, split)
        suites.append(dict(split=split, original=str(original), copied=str(path),
                           sha256=sha, cases=len(suite['cases'])))
    return {**report, 'suites': suites}


def validate_checkpoint(data, cfg, seed, step=None):
    if (data.get('schema') != 'curriculum_dqn_v1' or data['config'] != cfg
        or data['method'] != 'direct' or data['seed'] != seed or data['actions'] != list(ACTIONS)
        or data['source_hash'] != source_hash() or data['environment_hash'] != environment_hash()
        or data['stage']['max_depth'] != 4 or data['stage']['index'] != 1
        or (step is not None and data['global_step'] != step)):
        raise ValueError('Not a matching Direct-4 checkpoint')


def resume_path(cfg, seed, path):
    path = resolve(path).resolve()
    folder = (run_path(cfg, 'direct', seed)/'checkpoints').resolve()
    if path.parent != folder or path.suffix != '.pt':
        raise ValueError('Resume accepts only this seed\'s own Direct-4 checkpoint, never an old model')
    return path
