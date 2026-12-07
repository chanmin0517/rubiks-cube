"""Pair identical cases between first covering curriculum stage and final model."""
import argparse
from pathlib import Path
import numpy as np
from lab.common import load_config, suite_path, file_hash
from lab.prepare import read_suite
from diagnostics.common import write_csv, write_json
from .report import read_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    cfg = load_config(args.config)
    results, dirs, _, _ = read_results(args.inputs)
    suite_file = suite_path(cfg, 'test')
    sha = file_hash(suite_file)
    if any(r['suite_sha256'] != sha for r in results.values()):
        raise ValueError('Evaluation suite differs')
    cases = read_suite(suite_file)['cases']
    expected = np.asarray([c['id'] for c in cases])
    schedule = []
    step = 0
    for stage in cfg['curriculum_stages']:
        step += stage['steps']
        schedule.append((stage['max_depth'], step))
    rows = []
    for seed in cfg['train_seeds']:
        for depth in range(1, cfg['direct_max_depth']+1):
            cap, reference_step = next((cap, s) for cap, s in schedule if cap >= depth)
            keys = [('curriculum', seed, s) for s in (reference_step, cfg['total_steps'])]
            if any(k not in dirs for k in keys):
                continue
            arrays = []
            for key in keys:
                with np.load(dirs[key] / 'outcomes.npz', allow_pickle=False) as stored:
                    if not np.array_equal(stored['ids'], expected):
                        raise ValueError('Case ids/order differ')
                    arrays.append(stored['success'].copy())
            mask = np.asarray([c['kind']=='unique_walk' and c['depth']==depth for c in cases])
            before, after = (a[mask] for a in arrays)
            n = len(before)
            rows.append(dict(method='curriculum', seed=seed, depth=depth,
                             reference_step=reference_step, final_step=cfg['total_steps'],
                             n_cases=n, solved_before=int(before.sum()), solved_final=int(after.sum()),
                             solved_both=int((before & after).sum()),
                             lost=int((before & ~after).sum()), gained=int((~before & after).sum()),
                             delta_pp=100*float(after.mean()-before.mean()),
                             reference_checkpoint_sha256=results[keys[0]]['checkpoint_sha256'],
                             final_checkpoint_sha256=results[keys[1]]['checkpoint_sha256'],
                             suite_sha256=sha, split='test_posthoc'))
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/'same_state_reference_to_final.csv', rows)
    write_json(output/'provenance.json', dict(suite_path=str(suite_file), suite_sha256=sha,
               comparison='first covering stage to predeclared final 1M, identical case IDs',
               model_selection=False, training_performed=False))


if __name__ == '__main__':
    main()
