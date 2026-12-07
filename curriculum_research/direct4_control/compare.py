"""Compare measured Direct-4, Direct-10, Curriculum-10 snapshots only."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from lab.common import digest, file_hash, resolve, source_hash, write_csv, write_json
from checkpoint_analysis.report import stats, weighted_overall
from .common import (SEEDS, STEPS, config, audit_baseline, checked_suite)

LABELS = ('Direct-4', 'Direct-10', 'Curriculum-10')
METRICS = ('success_rate','mean_solution_moves','state_revisit_ratio',
           'immediate_inverse_ratio','timeout_rate')


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['label'],row['step'],row['kind'],row['depth']].append(row)
    result = []
    for (label,step,kind,depth), items in sorted(groups.items()):
        for metric in METRICS:
            result.append(dict(label=label,step=step,kind=kind,depth=depth,metric=metric,
                               **stats([r[metric] for r in items])))
    return result


def late_changes(overall):
    lookup = {(r['label'],r['seed'],r['step']):r for r in overall}
    result = []
    for label in LABELS:
        for seed in SEEDS:
            final = lookup.get((label,seed,1000000))
            for step in (600000,800000):
                before = lookup.get((label,seed,step))
                if before and final:
                    result.append(dict(label=label,seed=seed,from_step=step,to_step=1000000,
                        easy_1_4_delta_pp=100*(final['easy_1_4_macro']-before['easy_1_4_macro']),
                        all_1_15_delta_pp=100*(final['macro_success']-before['macro_success'])))
    return result


def load_observations(direct4, references, split, allow_partial=False):
    cfg = config()
    baseline, baseline_record = audit_baseline(cfg)
    suite, suite_file, sha = checked_suite(cfg, split)
    counts = defaultdict(int)
    for case in suite['cases']:
        counts[case['kind'],case['depth']] += 1
    manifest = json.loads((resolve(direct4)/'evaluation_manifest.json').read_text(encoding='utf-8'))
    if (manifest['suite_sha256'] != sha or manifest['split'] != split
        or manifest['config_hash'] != digest(cfg) or manifest['evaluation_limit'] != 100):
        raise ValueError('Direct-4 evaluation split/config differs')
    records = []
    for label, folder in [('Direct-4',resolve(direct4))] + [(None,resolve(p)) for p in references]:
        for path in sorted(folder.glob('models/*/summary.json')):
            record = json.loads(path.read_text(encoding='utf-8'))
            name = label or {'direct':'Direct-10','curriculum':'Curriculum-10'}[record['method']]
            expected_config = cfg if name=='Direct-4' else baseline
            expected_split = split if name=='Direct-4' else 'test_posthoc'
            if split!='test' and name!='Direct-4':
                raise ValueError('Test-only reference summaries cannot be mixed with development')
            if (record['suite_sha256'] != sha or record.get('split', 'test_posthoc') != expected_split
                or record['config_hash'] != digest(expected_config)
                or record['training_source_hash'] != source_hash() or record['eval_max_steps'] != 100
                or record['parameter_sha256'] != record['parameter_hash_after']):
                raise ValueError(f'Incompatible observation: {path}')
            # Link every published observation back to the unchanged stored model file.
            if file_hash(record['checkpoint']) != record['checkpoint_sha256']:
                raise ValueError(f'Original checkpoint changed: {record["checkpoint"]}')
            if {(g['kind'],g['depth']):g['n_cases'] for g in record['groups']} != dict(counts):
                raise ValueError('Evaluation group counts differ')
            records.append(dict(record, label=name, summary_file=str(path)))
    keys = [(r['label'],r['seed'],r['actual_step']) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate model observations')
    expected = {(label,seed,step) for label in LABELS for seed in SEEDS for step in STEPS}
    if set(keys)-expected:
        raise ValueError('Unexpected method/seed/checkpoint grid')
    missing = sorted(expected-set(keys))
    if missing and not allow_partial:
        raise FileNotFoundError(f'Missing {len(missing)} checkpoint measurements; use --allow-partial explicitly')
    if not records:
        raise FileNotFoundError('No measurements; results will not be fabricated')
    return records, dict(suite_sha256=sha,suite_path=str(suite_file),split=split,
                         config_direct4=cfg,baseline=baseline_record,missing=missing)


def build(direct4, references, output, split='test', allow_partial=False):
    records, provenance = load_observations(direct4,references,split,allow_partial)
    out = resolve(output)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=False)
    rows, overall = [], []
    for r in records:
        meta = dict(label=r['label'],seed=r['seed'],step=r['actual_step'],
                    trained_max_depth=r['trained_max_depth'],checkpoint=r['checkpoint'],
                    checkpoint_sha256=r['checkpoint_sha256'],suite_sha256=r['suite_sha256'],
                    split=split,summary_file=r['summary_file'])
        rows.extend(dict(meta, **g) for g in r['groups'])
        summary = weighted_overall(r['groups'],r['trained_max_depth'])
        summary['easy_1_4_macro'] = statistics.mean(g['success_rate'] for g in r['groups']
                                                 if g['kind']=='unique_walk' and g['depth']<=4)
        summary['deep_5_15_macro'] = statistics.mean(g['success_rate'] for g in r['groups']
                                                  if g['kind']=='unique_walk' and g['depth']>=5)
        overall.append(dict(meta,**summary))
    agg = aggregate(rows)
    late = late_changes(overall)
    write_csv(out/'per_seed_depth_metrics.csv',rows)
    write_csv(out/'per_seed_overall.csv',overall)
    write_csv(out/'mean_std_ci_by_depth.csv',agg)
    write_csv(out/'late_per_seed_changes.csv',late)
    overall_ci=[]
    for label in LABELS:
        for step in STEPS:
            items=[r for r in overall if r['label']==label and r['step']==step]
            if items:
                for metric in ('macro_success','micro_success','easy_1_4_macro','deep_5_15_macro'):
                    overall_ci.append(dict(label=label,step=step,metric=metric,
                                           **stats([r[metric] for r in items])))
    write_csv(out/'overall_mean_std_ci.csv',overall_ci)
    pairs=[]
    by_key={(r['label'],r['seed'],r['step'],r['kind'],r['depth']):r for r in rows}
    for left,right in (('Direct-4','Direct-10'),('Direct-4','Curriculum-10'),('Curriculum-10','Direct-10')):
        for key,a in by_key.items():
            label,seed,step,kind,depth=key
            b=by_key.get((right,seed,step,kind,depth))
            if label==left and b:
                pairs.append(dict(left=left,right=right,seed=seed,step=step,kind=kind,depth=depth,
                                  success_difference_pp=100*(a['success_rate']-b['success_rate']),
                                  suite_sha256=provenance['suite_sha256']))
    write_csv(out/'paired_seed_differences.csv',pairs)
    paired_stats=[]
    for key in sorted({(r['left'],r['right'],r['step'],r['kind'],r['depth']) for r in pairs}):
        left,right,step,kind,depth=key
        values=[r['success_difference_pp'] for r in pairs if
                (r['left'],r['right'],r['step'],r['kind'],r['depth'])==key]
        paired_stats.append(dict(left=left,right=right,step=step,kind=kind,depth=depth,**stats(values)))
    write_csv(out/'paired_seed_difference_ci.csv',paired_stats)
    stability=[]
    for label in LABELS:
        for seed in SEEDS:
            vals=sorted((r for r in overall if r['label']==label and r['seed']==seed),key=lambda r:r['step'])
            if vals:
                rates=[r['macro_success'] for r in vals]
                stability.append(dict(label=label,seed=seed,observed_steps=[r['step'] for r in vals],
                    observed_grid_mean=statistics.mean(rates),
                    observed_grid_std=statistics.stdev(rates) if len(rates)>1 else None,
                    largest_adjacent_drop_pp=max([0]+[100*(a-b) for a,b in zip(rates,rates[1:])]),
                    first_zero_after_positive=next((r['step'] for i,r in enumerate(vals)
                         if r['macro_success']==0 and any(v>0 for v in rates[:i])),None)))
    write_csv(out/'observed_grid_stability.csv',stability)
    provenance.update(measured_models=len(records), selection='No test-based model choice; final endpoint remains 1M',
                      limits='n=3 training seeds; t intervals are uncertain; walk depth is not shortest distance; '
                      'Direct-4 vs Curriculum-10 also changes the training range and cannot isolate curriculum order',
                      policy='Greedy, 100 actions; no training during evaluation',
                      observations=[{k:r[k] for k in ('label','seed','actual_step','checkpoint_sha256','summary_file')}
                                    for r in records], training_performed=False)
    write_json(out/'provenance.json',provenance)
    render(out,agg,overall,late,provenance['suite_sha256'],split)
    print(f'CSV and six PNG plots saved: {out}')
    return out


def render(out,agg,overall,late,sha,split,fixture=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    colors=dict(zip(LABELS,('#2b8cbe','#d95f0e','#31a354')))
    plt.rcParams.update({'font.size':12,'axes.grid':True,'grid.alpha':.2})
    footer=('TEST FIXTURE, NOT RESEARCH RESULTS' if fixture else
            f'{split.upper()} | suite {sha[:12]} | Greedy, 100 actions | 3 seeds | Direct-4 range 1-4; others final range 1-10')
    def save(fig,name):
        fig.tight_layout(rect=(0,.07,1,.98))
        fig.text(.5,.015,footer,ha='center',fontsize=9)
        fig.savefig(Path(out)/(name+'.png'),dpi=180,facecolor='white')
        plt.close(fig)
    def curve(ax,label,depth):
        values=sorted((r for r in agg if r['label']==label and r['kind']=='unique_walk'
                       and r['depth']==depth and r['metric']=='success_rate'),key=lambda r:r['step'])
        if values:
            ax.errorbar([r['step']/1e6 for r in values],[100*r['mean'] for r in values],
                        yerr=[0 if r['std'] is None else 100*r['std'] for r in values],
                        marker='o',label=label,color=colors[label],capsize=2)
        ax.set(xlabel='Training steps (millions)',ylabel='Success (%)',ylim=(0,101))
    fig,axes=plt.subplots(2,3,figsize=(13.33,7.5))
    for ax,depth in zip(axes.flat,(1,2,4,6,8,10)):
        curve(ax,'Direct-4',depth);ax.set_title(f'Direct-4: evaluation depth {depth}');ax.legend(fontsize=8)
    save(fig,'01_direct4_learning_depths_mean_std')
    fig,axes=plt.subplots(2,3,figsize=(13.33,7.5))
    for ax,depth in zip(axes.flat,(1,2,4,6,8,10)):
        for label in ('Direct-4','Direct-10'):curve(ax,label,depth)
        ax.set_title(f'Evaluation depth {depth}');ax.legend(fontsize=8)
    save(fig,'02_direct4_vs_direct10_process')
    fig,ax=plt.subplots(figsize=(13.33,7.5))
    for label in LABELS:
        values=sorted((r for r in agg if r['label']==label and r['step']==1000000
                       and r['kind']=='unique_walk' and r['metric']=='success_rate'),key=lambda r:r['depth'])
        if values:
            ax.errorbar([r['depth'] for r in values],[100*r['mean'] for r in values],
                        yerr=[0 if r['std'] is None else 100*r['std'] for r in values],
                        marker='o',label=label,color=colors[label],capsize=2)
    ax.axvline(4.5,ls='--',color='grey');ax.axvline(10.5,ls=':',color='grey')
    ax.set(title='Final 1M-step models: mean +/- training-seed SD',xlabel='Evaluation scramble generation depth',
           ylabel='Success (%)',ylim=(0,101),xticks=list(range(1,16)));ax.legend()
    save(fig,'03_three_models_final_depths')
    fig,axes=plt.subplots(1,4,figsize=(13.33,7.5))
    for ax,depth in zip(axes,range(1,5)):
        for x,label in enumerate(LABELS):
            values=[r['mean'] for r in agg if r['label']==label and r['step']==1000000
                    and r['kind']=='unique_walk' and r['depth']==depth and r['metric']=='success_rate']
            if values:ax.bar(x,100*values[0],color=colors[label])
        ax.set(title=f'Depth {depth}, final 1M',xticks=range(3),xticklabels=LABELS,ylim=(0,101),ylabel='Success (%)')
        ax.tick_params(axis='x',rotation=65)
    save(fig,'04_final_easy_depths')
    fig,axes=plt.subplots(1,2,figsize=(13.33,7.5))
    for ax,start in zip(axes,(600000,800000)):
        for x,label in enumerate(LABELS):
            vals=[r['easy_1_4_delta_pp'] for r in late if r['label']==label and r['from_step']==start]
            if vals:
                summary=stats(vals)
                ax.bar(x,summary['mean'],color=colors[label],alpha=.7)
                ax.scatter(np.full(len(vals),x),vals,color='black',zorder=3)
        ax.axhline(0,color='grey');ax.set(title=f'{start/1e6:.1f}M to 1.0M: same seeds',
                xticks=range(3),xticklabels=LABELS,ylabel='Easy depths 1-4 change (pp)')
    save(fig,'05_late_easy_performance_changes')
    fig,axes=plt.subplots(1,3,figsize=(13.33,7.5))
    for ax,label in zip(axes,LABELS):
        for seed in SEEDS:
            vals=sorted((r for r in overall if r['label']==label and r['seed']==seed),key=lambda r:r['step'])
            if vals:ax.plot([r['step']/1e6 for r in vals],[100*r['easy_1_4_macro'] for r in vals],'.-',label=f'Seed {seed}')
        points=[]
        for step in STEPS:
            vals=[r['easy_1_4_macro'] for r in overall if r['label']==label and r['step']==step]
            if vals:points.append((step,stats(vals)))
        if points:
            # Raw t confidence interval can exceed [0,100]; never fabricate clipped measurements.
            ax.errorbar([s/1e6 for s,r in points],[100*r['mean'] for s,r in points],
                yerr=[0 if r['ci_low'] is None else 100*(r['mean']-r['ci_low']) for s,r in points],
                fmt='ko',capsize=2,label='Mean, 95% t CI')
        ax.set(title=label,xlabel='Training steps (millions)',ylabel='Depths 1-4 macro success (%)')
        ax.legend(fontsize=8)
    save(fig,'06_seed_trajectories_and_confidence_intervals')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--direct4',required=True)
    parser.add_argument('--references',nargs='+',default=[
        'checkpoint_analysis_runs/verified_001/even_001','checkpoint_analysis_runs/verified_001/odd_001'])
    parser.add_argument('--output',required=True)
    parser.add_argument('--split',choices=('test',),default='test')
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    build(args.direct4,args.references,args.output,args.split,args.allow_partial)


if __name__=='__main__':main()
