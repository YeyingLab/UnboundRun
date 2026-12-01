"""Checkpoint handoff, four-stage completion gates and Parkour cache isolation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from wancond.parkour_training import build_plan, choose_freest_gpus, check_training_cache, training_command, validate_stage


class ParkourTraining(unittest.TestCase):
    def test_stage3_small_dataset_has_batches_on_all_four_ranks(self):
        from accelerate.data_loader import BatchSamplerShard
        from train_stage3_ref_magpie import training_loader
        loader = training_loader([0, 1], batch_size=1, num_workers=0, keep_partial=True)
        for rank in range(4):
            batches = list(BatchSamplerShard(loader.batch_sampler, num_processes=4, process_index=rank,
                                            split_batches=False, even_batches=True))
            self.assertEqual(len(batches), 1)
            self.assertEqual(len(batches[0]), 1)
            self.assertIn(batches[0][0], (0, 1))

    def test_selects_four_highest_free_after_other_jobs_change(self):
        free = {'0': 130, '1': 80, '2': 120, '3': 100, '4': 132, '5': 119, '6': 115, '7': 105}
        self.assertEqual(choose_freest_gpus(free), ['4', '0', '2', '5'])
        free['1'] = 139
        self.assertEqual(choose_freest_gpus(free), ['1', '4', '0', '2'])

    def test_stage2_and_stage3_cli_keep_parkour_contract(self):
        import torch
        import safetensors.torch as st
        from gamemaster.models.gamemaster_dit import GameMasterDiT, tiny_config
        from wancond.cond import attach_cond
        torch.set_num_threads(1)
        torch.manual_seed(12)
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / 'cache'
            cache.mkdir()
            config = dict(dataset='parkour_v3', reference_type='clip_first_rgb', first_frame_condition=True,
                          size=[64, 32], ref_size=[64, 32], frames=81, fps=16)
            entries = [dict(file=f'clip_{split}.pt', split=split, prompt='parkour', signature='test',
                            reference_type='clip_first_rgb', video=split) for split in ('train', 'val')]
            (cache / 'cache_manifest.json').write_text(json.dumps(dict(config=config, clips=entries)))
            torch.save(dict(emb={p:torch.randn(512, 4096) * .01 for p in ('parkour', '')}, text_len=512),
                       cache / 'text_table.pt')
            for entry in entries:
                torch.save(dict(latent=torch.randn(48, 21, 2, 4), cond=torch.randn(48, 21, 2, 4),
                                ref_latent=torch.randn(48, 1, 2, 4), prompt='parkour',
                                cache_signature='test', split=entry['split'], video=entry['video']), cache / entry['file'])
            model = attach_cond(GameMasterDiT(**tiny_config(), causal=True, zero_init_head=False))
            torch.nn.init.normal_(model.cond_embedding.weight, std=.02)
            initial = root / 'initial.safetensors'
            st.save_file({k:v.to(torch.bfloat16).contiguous() for k,v in model.state_dict().items()}, str(initial))
            for stage in (2, 3):
                output = root / f'stage{stage}'
                steps = 1 if stage == 2 else 2
                command = [sys.executable, str(project / f'train_stage{stage}_parkour.py'),
                           '--data', str(cache), '--out', str(output), '--dry_run', '--max_steps', str(steps),
                           '--warmup', '1', '--save_every', str(steps), '--student_save_every', str(steps),
                           '--num_workers', '0', '--log_every', '1']
                if stage == 2:
                    command += ['--init', str(initial), '--val_every', '1', '--val_batches', '1']
                else:
                    command += ['--student_ckpt', str(root / 'stage2/ema/ema_step1.safetensors'),
                                '--teacher_ckpt', str(initial)]
                result = subprocess.run(command, cwd=project, capture_output=True, text=True, timeout=120,
                                        env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                split = json.loads((output / 'split.json').read_text())
                self.assertEqual(split['dataset'], 'parkour_v3')
                self.assertEqual(split['conditioning'], ['whitebox_video', 'clip_first_rgb', 'prompt'])
                self.assertEqual(split['world_size'], 1)
                self.assertTrue((output / 'dits' / f'dit_step{steps}.safetensors').is_file())
                self.assertTrue((output / 'ema' / f'ema_step{steps}.safetensors').is_file())
                if stage == 3:
                    records = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
                    self.assertTrue(any(r['student_grad_norm'] > 0 for r in records))
                    self.assertTrue(all(r['critic_grad_norm'] > 0 for r in records))

    def test_checkpoint_handoffs_and_four_gpu_commands(self):
        plan = build_plan('/tmp/project/runs/parkour_stage0', '4,0,2,5')
        stages = plan['stages']
        self.assertEqual(plan['world_size'], 4)
        self.assertEqual([s['settings']['max_steps'] for s in stages], [10000, 6000, 12000, 500])
        self.assertEqual(stages[1]['settings']['init'], stages[0]['final_student'])
        self.assertEqual(stages[2]['settings']['init'], stages[1]['final_student'])
        self.assertEqual(stages[3]['settings']['student_ckpt'], stages[2]['final_ema'])
        self.assertEqual(stages[3]['settings']['teacher_ckpt'], stages[0]['final_student'])
        self.assertEqual(stages[3]['settings']['num_gen_frames'], 20)
        for stage in stages:
            command = training_command('/project', stage)
            self.assertEqual(command[:3], ['bash', '/project/scripts/run_parkour.sh', f'train{stage["stage"]}'])

    def test_completion_rejects_wrong_gpu_count_and_missing_final_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = build_plan(Path(directory), '0,2,4,5', (1, 1, 1, 2), preflight=True)
            stage = plan['stages'][3]
            root = Path(stage['run'])
            root.mkdir()
            split = dict(stage=3, dataset='parkour_v3', conditioning=plan['conditioning'], world_size=2)
            (root / 'split.json').write_text(json.dumps(split))
            with self.assertRaisesRegex(RuntimeError, 'GPU count'):
                validate_stage(stage, 4, check_weights=False)
            split['world_size'] = 4
            (root / 'split.json').write_text(json.dumps(split))
            (root / 'train.log').write_text('STAGE3_DONE\n')
            records = [dict(step=i, dmd_loss=.1, critic_loss=.3, dmd_grad_norm=.2,
                            student_grad_norm=0. if i == 1 else .1, critic_grad_norm=.2) for i in (1, 2)]
            (root / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
            with self.assertRaises(FileNotFoundError):
                validate_stage(stage, 4, check_weights=False)
            for name in (stage['final_student'], stage['final_ema'], str(root / 'critic/critic_step2.safetensors')):
                path = Path(name)
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b'fixture')
            self.assertEqual(validate_stage(stage, 4, check_weights=False)['status'], 'passed')
            records[1]['student_grad_norm'] = 0.
            (root / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
            with self.assertRaisesRegex(RuntimeError, 'post-first-step'):
                validate_stage(stage, 4, check_weights=False)

    def test_character_reference_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cache_manifest.json'
            config = dict(dataset='parkour_v3', reference_type='clip_first_rgb', first_frame_condition=True,
                          size=[832, 480], ref_size=[832, 480], frames=81, fps=16)
            path.write_text(json.dumps(dict(config=config, clips=[dict(file='x.pt', reference_type='character_front')])))
            with self.assertRaisesRegex(ValueError, 'Incompatible reference'):
                check_training_cache(directory)


if __name__ == '__main__':
    unittest.main()
