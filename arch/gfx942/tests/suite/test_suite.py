"""CPU-only runner tests; never connect to Slurm or launch ktest."""

import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import run_suite as suite


class RunnerTests(unittest.TestCase):
    def test_manifest(self):
        for manifest in ('qwen4.json', 'engines.json', 'bench.json'):
            cases = json.loads((suite.HERE / manifest).read_text())
            for name, case in cases.items():
                self.assertTrue((suite.HERE / case['script']).is_file(), name)
                self.assertTrue(case['jobs'], name)

    def test_b8_is_case_local(self):
        cases = json.loads((suite.HERE / 'qwen4.json').read_text())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            env = {'B8': 'inherited'}
            for name in ('gdn-a-b8', 'gdn-a', 'gdn-fused-b8', 'gdn-fused'):
                case = dict(cases[name], script='test.py')
                source, output = next(suite.job_files(root, case['jobs']))
                source.parent.mkdir(parents=True)
                with patch.object(suite.subprocess, 'run') as run, patch.object(suite, 'dispatch') as dispatch:
                    def command(args, **kwargs):
                        if args[2] == 'build':
                            source.touch()
                        return suite.subprocess.CompletedProcess(args, 0, stdout='PASS')

                    run.side_effect = command
                    row = suite.run_case(name, case, root, env, 1)
                    self.assertEqual(row['status'], 'PASS')
                    expected = {'B8': '1'} if name.endswith('-b8') else {}
                    self.assertEqual([call.kwargs['env'] for call in run.call_args_list], [expected, expected])
                    dispatch.assert_called_once_with(source, output, expected, 1)
                    self.assertEqual(env, {'B8': 'inherited'})

    def test_profile_staging(self):
        def remote(command, **kwargs):
            stage = Path(command[-1])
            (stage / 'out.bin').write_bytes(b'out')
            (stage / 'plasm_prof.bin').write_bytes(b'fresh')

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'job.bin'
            source.touch()
            output = root / 'result/out.bin'
            output.parent.mkdir()
            profile = output.with_name('plasm_prof.bin')
            profile.write_bytes(b'stale')
            env = {'PLASM_SLURM_JOB': '123', 'PLASM_PROF': '1'}
            with patch.object(suite, 'validate', return_value=3), patch.object(suite.subprocess, 'run', remote):
                suite.dispatch(source, output, env, 1)
            self.assertEqual(output.read_bytes(), b'out')
            self.assertEqual(profile.read_bytes(), b'fresh')

    def test_status(self):
        for output in ['PASS\n--- 0 FAIL\n', '--- 13 checks, 0 FAIL', 'PASS mismatch=0']:
            self.assertFalse(suite.failed(output), output)
        for output in ['FAIL', 'VERIFICATION FAILED!', 'SOME FAIL', '10 FAIL', 'err=0 FAIL', 'GPU: MISMATCH']:
            self.assertTrue(suite.failed(output), output)

    def test_no_local_fallback(self):
        with patch.dict('os.environ', {'PLASM_SLURM_JOB': '123', 'KTEST_DIR': 'scratch'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'KTEST_HOST'):
                suite.environment()

    def test_partial_rebuild(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = {'acc_*.bin': 'out_*.bin'}
            ref = root / 'acc_ref.bin'
            candidate = root / 'acc_cand.bin'
            ref.write_bytes(b'old')
            (root / 'out_ref.bin').write_bytes(b'old result')
            before = {ref: suite.fingerprint(ref)}
            candidate.write_bytes(b'new')
            with self.assertRaisesRegex(ValueError, 'fresh .*acc_ref.bin'):
                suite.fresh_jobs(root, jobs, before)
            ref.unlink()
            with self.assertRaisesRegex(ValueError, 'old output'):
                suite.fresh_jobs(root, jobs, before)
            ref.write_bytes(b'new reference')
            self.assertEqual(suite.fresh_jobs(root, jobs, before),
                             [(candidate, root / 'out_cand.bin'), (ref, root / 'out_ref.bin')])

    def test_ambiguous_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('ref', 'cand'):
                (root / name).touch()
            with self.assertRaisesRegex(ValueError, 'share output'):
                suite.fresh_jobs(root, {'ref': 'out', 'cand': 'out'}, {})
            with self.assertRaisesRegex(ValueError, 'wildcards'):
                suite.fresh_jobs(root, {'acc_*.bin': 'out.bin'}, {})

    def test_job(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'acc_case_ref.bin'
            raw = bytearray(128 + 260)
            struct.pack_into('<IIQQ', raw, 0, 0x5453544B, 1, 4096, 260)
            struct.pack_into('<III', raw, 80, 64, 64, 65536)
            path.write_bytes(raw)
            self.assertEqual(suite.validate(path), 260)
            pairs = suite.job_files(root, {'acc_*.bin': 'out_*.bin'})
            self.assertEqual(list(pairs), [(path, root / 'out_case_ref.bin')])
            struct.pack_into('<I', raw, 88, 65537)
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, 'LDS'):
                suite.validate(path)

    def test_kernarg_fixup_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'job.bin'
            size = 1024
            raw = bytearray(128 + size)
            struct.pack_into('<IIQQ', raw, 0, 0x5453544B, 1, 4096, size)
            for mask in (0, 1, 0b1001, 1 << 63):
                with self.subTest(mask=mask):
                    end = size - 8 * mask.bit_length()
                    struct.pack_into('<QQIIIIQ', raw, 64, 0, end, 64, 64, 0, 0, mask)
                    path.write_bytes(raw)
                    self.assertEqual(suite.validate(path), size)
                    struct.pack_into('<Q', raw, 72, end + 1)
                    path.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, 'launch 0 kernarg'):
                        suite.validate(path)


if __name__ == '__main__':
    unittest.main()
