"""Unit tests and a bounded, disposable resume smoke test; no research run."""
import copy
import gc
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from cube_env import ACTIONS, Cube
from lab.common import digest, load_config, run_path, suite_path
from lab.dqn import epsilon_at, QNetwork
from lab.engine import Engine
from lab.environment import valid_scramble
from lab.schedule import phase_at
from checkpoint_analysis.run import parameter_hash
from direct4_control.common import (SEEDS, STEPS, config, check_matched, checked_suite,
                                    resume_path, validate_checkpoint)
from direct4_control.evaluate import measure
from direct4_control.compare import aggregate, late_changes, render, load_observations


def equal(test, left, right):
    if isinstance(left, torch.Tensor):
        test.assertTrue(torch.equal(left,right))
    elif isinstance(left, dict):
        test.assertEqual(set(left),set(right))
        for key in left:equal(test,left[key],right[key])
    elif isinstance(left,(list,tuple)):
        test.assertEqual(len(left),len(right))
        for a,b in zip(left,right):equal(test,a,b)
    else:
        test.assertEqual(left,right)


class Direct4ControlTests(unittest.TestCase):
    def test_only_effective_sampling_depth_changes(self):
        cfg, baseline = config(), load_config()
        differences = check_matched(cfg,baseline)
        self.assertEqual({r['key'] for r in differences},
                         {'direct_max_depth','experiment','experiments_root','curriculum_stages'})
        self.assertEqual(cfg['checkpoint_every'],100000)
        self.assertEqual(STEPS,tuple(range(100000,1000001,100000)))
        self.assertEqual(cfg['max_episode_steps'],30)
        self.assertEqual(cfg['eval_max_steps'],100)
        for key in ('learning_rate','epsilon_decay_steps','batch_size','success_reward'):
            invalid=copy.deepcopy(cfg);invalid[key] += 1
            with self.assertRaises(ValueError):check_matched(invalid,baseline)

    def test_fixed_phase_and_full_sampling_support(self):
        cfg=config()
        for step in (0,99999,100000,199999,200000,399999,600000,800000,999999,1000000):
            self.assertEqual(phase_at(step,'direct',cfg),dict(index=1,max_depth=4,start=0,end=1000000))
        e=Engine(cfg,'direct',22)
        values=[e.depth_rng.randint(1,e.phase['max_depth']) for _ in range(2000)]
        self.assertEqual(set(values),{1,2,3,4})
        for seed in range(100):
            for depth in range(1,5):
                cube=Cube();moves=cube.scramble(depth,seed=seed)
                self.assertTrue(valid_scramble(moves))

    def test_fresh_initialization_for_all_seeds_matches_original_pairing(self):
        cfg,baseline=config(),load_config()
        hashes=[]
        for seed in SEEDS:
            # A fresh Engine must never load any stored model weights.
            with patch('torch.load',side_effect=AssertionError('Warm start forbidden')):
                e=Engine(cfg,'direct',seed)
            self.assertEqual((e.global_step,e.updates,e.replay.size),(0,0,0))
            self.assertFalse(e.optimizer.state)
            self.assertEqual(epsilon_at(0,cfg),1.)
            equal(self,e.model.state_dict(),e.target.state_dict())
            initial=digest([p.detach().cpu().tolist() for p in e.model.parameters()])
            original=json.loads((run_path(baseline,'direct',seed)/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(initial,original['initial_weights_hash'])
            hashes.append(initial)
            del e;gc.collect()
        self.assertEqual(len(set(hashes)),3)

    def test_resume_preserves_optimizer_replay_rng_and_next_trajectory(self):
        # Actual matched hyperparameters; only 1,005+2*7 disposable transitions.
        cfg=config();e=Engine(cfg,'direct',22)
        for _ in range(1005):e.one_step()
        self.assertEqual(e.updates,2) # updates at 1000 and 1004
        self.assertTrue(e.optimizer.state)
        with tempfile.TemporaryDirectory(prefix='UNIT_ONLY_direct4_resume_') as folder:
            path=Path(folder)/'checkpoint.pt';e.save(path,exclusive=True)
            before=copy.deepcopy(e.state_dict())
            expected=[e.one_step() for _ in range(7)]
            restored=Engine.restore(path,cfg,'direct',22)
            equal(self,before,restored.state_dict())
            self.assertEqual([restored.one_step() for _ in range(7)],expected)
            equal(self,e.state_dict(),restored.state_dict())
            self.assertLess(e.global_step,1100)
            with self.assertRaises(FileExistsError):e.save(path,exclusive=True)
            with self.assertRaises(ValueError):Engine.restore(path,load_config(),'direct',22)

    def test_checkpoint_identity_and_old_resume_rejected(self):
        cfg=config();e=Engine(cfg,'direct',22)
        data=e.state_dict();validate_checkpoint(data,cfg,22,0)
        wrong=dict(data,config=load_config())
        with self.assertRaises(ValueError):validate_checkpoint(wrong,cfg,22)
        old=run_path(load_config(),'direct',22)/'checkpoints/latest.pt'
        with self.assertRaises(ValueError):resume_path(cfg,22,old)
        wrong_seed=run_path(cfg,'direct',42)/'checkpoints/latest.pt'
        with self.assertRaises(ValueError):resume_path(cfg,22,wrong_seed)
        correct=run_path(cfg,'direct',22)/'checkpoints/latest.pt'
        self.assertEqual(resume_path(cfg,22,correct),correct.resolve())

    def test_evaluation_reuses_pure_greedy_and_does_not_change_weights(self):
        cfg=config();model=QNetwork(cfg['hidden_sizes'])
        with torch.no_grad():
            for parameter in model.parameters():parameter.zero_()
            model.net[-1].bias[1]=1
        cases=[]
        for move in ('U','F'):
            cube=Cube();cube.move(move)
            cases.append(dict(id='UNIT_ONLY_'+move,kind='unique_walk',depth=1,state=list(cube.state)))
        before=parameter_hash(model.state_dict());rng=torch.get_rng_state().clone()
        rows,info=measure(model,cases,100,'scalar')
        self.assertTrue(rows[0]['success']);self.assertEqual(rows[0]['actions'],[1])
        self.assertTrue(rows[1]['timeout']);self.assertEqual(rows[1]['actions_taken'],100)
        self.assertEqual(before,parameter_hash(model.state_dict()))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(model.training)

    def test_training_wrapper_delegates_without_warm_start(self):
        from direct4_control.train import execute
        with patch('direct4_control.train.prepare'),patch('direct4_control.train.train') as delegate:
            for seed in SEEDS:
                execute(seed)
                delegate.assert_called_with(config(),'direct',seed,resume=None)
            path=run_path(config(),'direct',22)/'checkpoints/latest.pt'
            execute(22,resume=path)
            delegate.assert_called_with(config(),'direct',22,resume=path.resolve())

    def test_comparison_stats_and_six_plots_are_test_fixtures_only(self):
        rows=[];overall=[]
        for label in ('Direct-4','Direct-10','Curriculum-10'):
            for seed,rate in zip(SEEDS,(.3,.5,.7)):
                for step in (600000,800000,1000000):
                    overall.append(dict(label=label,seed=seed,step=step,easy_1_4_macro=rate,macro_success=rate))
                    for depth in range(1,16):
                        rows.append(dict(label=label,seed=seed,step=step,kind='unique_walk',depth=depth,
                            success_rate=rate,mean_solution_moves=None,state_revisit_ratio=.2,
                            immediate_inverse_ratio=.1,timeout_rate=1-rate))
        result=aggregate(rows)
        selected=next(r for r in result if r['label']=='Direct-4' and r['step']==1000000
                      and r['depth']==1 and r['metric']=='success_rate')
        self.assertAlmostEqual(selected['mean'],.5);self.assertAlmostEqual(selected['std'],.2)
        self.assertEqual(selected['n'],3)
        changes=late_changes(overall)
        self.assertTrue(all(r['easy_1_4_delta_pp']==0 for r in changes))
        with tempfile.TemporaryDirectory(prefix='TEST_FIXTURES_NOT_RESULTS_') as folder:
            render(Path(folder),result,overall,changes,'UNIT_FIXTURE','unit',fixture=True)
            self.assertEqual(len(list(Path(folder).glob('*.png'))),6)

    def test_comparison_loader_recognizes_direct4_and_rejects_wrong_suite(self):
        # Input adapter fixture only, never published as an experimental result.
        cfg=config();baseline=load_config()
        with tempfile.TemporaryDirectory(prefix='UNIT_INPUT_ADAPTER_') as folder:
            root=Path(folder);model_folder=root/'models/fixture';model_folder.mkdir(parents=True)
            weights=root/'UNIT_FIXTURE.bin';weights.write_bytes(b'not a research checkpoint')
            from lab.common import file_hash,source_hash
            manifest=dict(suite_sha256='UNIT_SUITE',split='test',config_hash=digest(cfg),evaluation_limit=100)
            (root/'evaluation_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            record=dict(method='direct',seed=22,actual_step=100000,split='test',
                        suite_sha256='UNIT_SUITE',config_hash=digest(cfg),training_source_hash=source_hash(),
                        eval_max_steps=100,parameter_sha256='UNIT_WEIGHT',parameter_hash_after='UNIT_WEIGHT',
                        checkpoint=str(weights),checkpoint_sha256=file_hash(weights),
                        groups=[dict(kind='unique_walk',depth=1,n_cases=1)])
            (model_folder/'summary.json').write_text(json.dumps(record),encoding='utf-8')
            with patch('direct4_control.compare.audit_baseline',return_value=(baseline,{})),\
                 patch('direct4_control.compare.checked_suite',return_value=(
                    dict(cases=[dict(kind='unique_walk',depth=1)]),root/'suite.json','UNIT_SUITE')):
                records,provenance=load_observations(root,[],'test',allow_partial=True)
                self.assertEqual(records[0]['label'],'Direct-4')
                self.assertEqual(len(provenance['missing']),89)
                with self.assertRaises(FileNotFoundError):load_observations(root,[],'test')
                manifest['suite_sha256']='WRONG_SUITE'
                (root/'evaluation_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
                with self.assertRaises(ValueError):load_observations(root,[],'test',True)


if __name__=='__main__':unittest.main()
