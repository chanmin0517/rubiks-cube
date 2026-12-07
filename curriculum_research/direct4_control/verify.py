"""Preflight only: verify config/data/fresh initialization without training."""
import argparse
import gc
import json
from pathlib import Path
from lab.common import digest, file_hash, resolve, run_path, write_json
from lab.engine import Engine
from lab.schedule import phase_at
from .common import SEEDS, STEPS, config, audit_baseline, checked_suite


def verify(protected_inventory=None):
    cfg=config()
    baseline,report=audit_baseline(cfg)
    report['suites']=[]
    for split in ('development','test'):
        suite,path,sha=checked_suite(cfg,split)
        report['suites'].append(dict(split=split,path=str(path),sha256=sha,cases=len(suite['cases'])))
    report['fresh_models']=[]
    for seed in SEEDS:
        engine=Engine(cfg,'direct',seed)
        initial=digest([p.detach().cpu().tolist() for p in engine.model.parameters()])
        previous=json.loads((run_path(baseline,'direct',seed)/'manifest.json').read_text(encoding='utf-8'))
        matches=initial==previous['initial_weights_hash']
        if not matches or engine.global_step!=0 or engine.replay.size or engine.optimizer.state:
            raise AssertionError('Fresh paired initialization verification failed')
        report['fresh_models'].append(dict(seed=seed,initial_weight_hash=initial,
                same_paired_random_initialization_as_direct10=matches,
                loaded_trained_weights=False,step=0,replay_size=0,optimizer_state_empty=True))
        del engine;gc.collect()
    phase_checks=[phase_at(step,'direct',cfg) for step in (0,*STEPS)]
    if any(p!=dict(index=1,max_depth=4,start=0,end=1000000) for p in phase_checks):
        raise AssertionError('Direct maximum changed during training')
    report['fixed_maximum_at_all_checked_steps']=4
    report['checkpoint_cadence_steps']=list(STEPS)
    report['research_models_present']=[str(p) for seed in SEEDS for p in
                                      (run_path(cfg,'direct',seed)/'checkpoints').glob('*.pt')]
    if protected_inventory:
        inventory=json.loads(Path(protected_inventory).read_text(encoding='utf-8'))['files']
        changed=[r['path'] for r in inventory if not Path(r['path']).is_file() or file_hash(r['path'])!=r['sha256']]
        if changed:
            raise AssertionError(f'Original files changed: {changed}')
        report['protected_original_files_unchanged']=len(inventory)
        report['protected_original_checkpoint_files']=sum(r['path'].endswith('.pt') for r in inventory)
    report['training_executed']=False
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output')
    parser.add_argument('--protected-inventory')
    args=parser.parse_args()
    report=verify(args.protected_inventory)
    if args.output:
        write_json(resolve(args.output),report,exclusive=True)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
