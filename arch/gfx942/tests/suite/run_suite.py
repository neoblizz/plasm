#!/usr/bin/env python3
"""Build and check ktest cases locally, running only ktest on a held Slurm GPU.

Build ktest and the kernels first. Set KTEST_HOST, KTEST_DIR (home-relative
scratch) and PLASM_SLURM_JOB. See README.md for manifest conventions.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
REMOTE = HERE.parent / 'ktest/ktest_remote.sh'


def environment():
    env = os.environ.copy()
    job = env.get('PLASM_SLURM_JOB', '')
    if not re.fullmatch('[1-9][0-9]*', job):
        raise ValueError('set PLASM_SLURM_JOB to a held allocation ID')
    if not re.fullmatch(r'[\w.][\w.@-]*', env.get('KTEST_HOST', '')):
        raise ValueError('set KTEST_HOST to an SSH destination')
    scratch = env.get('KTEST_DIR', '')
    if not re.fullmatch(r'[\w.-]+(/[\w.-]+)*', scratch) or '..' in scratch.split('/'):
        raise ValueError('set KTEST_DIR to a remote home-relative scratch directory')
    env['KTEST_RUNNER'] = f'srun --jobid={job} --overlap -N1 -n1'
    env.pop('PYTHONOPTIMIZE', None)
    return env


def job_files(root, jobs):
    """Expand job -> output pairs, optionally with one matching filename glob."""
    for pattern, output in jobs.items():
        source = root / pattern
        if ('*' in str(Path(pattern).parent) or '*' in str(Path(output).parent)
                or pattern.count('*') > 1 or pattern.count('*') != output.count('*')):
            raise ValueError(f'expected matching filename wildcards: {pattern} -> {output}')
        if '*' not in source.name:
            yield source, root / output
            continue
        prefix, suffix = source.name.split('*')
        for path in sorted(source.parent.glob(source.name)):
            wildcard = path.name.removeprefix(prefix).removesuffix(suffix)
            yield path, root / output.replace('*', wildcard)


def fingerprint(path):
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def fresh_jobs(root, jobs, before):
    """Require a complete rebuild before a multi-job checker can use any output."""
    paths = []
    outputs = set()
    for pattern, target in jobs.items():
        pairs = list(job_files(root, {pattern: target}))
        if not pairs:
            raise ValueError(f'build did not produce a fresh {pattern}')
        for path, output in pairs:
            if fingerprint(path) == before.get(path):
                raise ValueError(f'build did not produce a fresh {path}')
            if output in outputs:
                raise ValueError(f'multiple jobs share output {output}')
            outputs.add(output)
        paths.extend(pairs)
    for target in jobs.values():
        if '*' in target:
            expected = root / target
            for output in expected.parent.glob(expected.name):
                if output not in outputs:
                    raise ValueError(f'old output without a fresh job: {output}')
    return paths


def validate(path):
    """Reject malformed jobs, out-of-image fixups and invalid launch LDS."""
    with path.open('rb') as stream:
        magic, count, arena, size = struct.unpack_from('<IIQQ', stream.read(64))
        if magic != 0x5453544B or not 0 < count <= 4096 or not 0 < size <= arena:
            raise ValueError(f'invalid ktest header: {path}')
        if path.stat().st_size != 64 + 64 * count + size:
            raise ValueError(f'wrong job length: {path}')
        for index in range(count):
            code, kernarg, grid, block, lds, _, fix_mask = struct.unpack_from('<QQIIIIQ', stream.read(64))
            if not grid or not block or code % 256 or code + 260 > size:
                raise ValueError(f'{path}: invalid launch {index}')
            if kernarg + 8 * fix_mask.bit_length() > size:
                raise ValueError(f'{path}: launch {index} kernarg or pointer fixup outside job image')
            position = stream.tell()
            stream.seek(64 + 64 * count + code)
            fixed, = struct.unpack('<I', stream.read(4))
            stream.seek(position)
            if not fixed <= lds <= 65536:
                raise ValueError(f'{path}: launch {index} requests {lds} bytes of LDS (fixed={fixed})')
    return size


def dispatch(source, output, env, timeout):
    expected = validate(source)
    with tempfile.TemporaryDirectory(dir=source.parent) as temp:
        stage = Path(temp) / ('suite-' + env['PLASM_SLURM_JOB'])
        stage.mkdir()
        os.link(source, stage / 'job.bin')
        subprocess.run(['bash', str(REMOTE), str(stage)], env=env, timeout=timeout, check=True)
        result = stage / 'out.bin'
        if result.stat().st_size != expected:
            raise ValueError(f'expected {expected} output bytes, got {result.stat().st_size}')
        output.parent.mkdir(parents=True, exist_ok=True)
        if env.get('PLASM_PROF'):
            profile = stage / 'plasm_prof.bin'
            if not profile.stat().st_size:
                raise ValueError('empty dispatch profile')
            profile.replace(output.with_name(profile.name))
        shutil.move(result, output)


def failed(text):
    """Some checkers exit zero on FAIL; others print e.g. '--- 0 FAIL'."""
    text = re.sub(r'(?:^|---|,) *0 +FAIL(?:ED|URES?|S)? *$', '', text, flags=re.I | re.M)
    return bool(re.search(r'\bFAIL(?:ED|URES?|S)?\b', text, re.I) or re.search(r'\bMISMATCH\s*$', text, re.M))


def run_case(name, case, base, env, timeout):
    script = (base / case['script']).resolve()
    root = script.parent
    jobs = case['jobs']
    row = dict(name=name, script=str(script), status='ERROR', jobs=0, timings={})
    start = time.monotonic()
    phase = 'build'
    mark = start
    print(f'\n=== {name} ===', flush=True)
    try:
        env = env.copy()
        if case.get('b8'):
            env['B8'] = '1'
        else:
            env.pop('B8', None)
        if case.get('profile'):
            env.update(PLASM_PROF='1', KTEST_VRAM='1')
        before = {path: fingerprint(path) for path, _ in job_files(root, jobs) if path.exists()}
        command = [sys.executable, str(script)]
        subprocess.run(command + shlex.split(case.get('build', 'build')), cwd=root,
                       env=env, timeout=timeout, check=True)
        paths = fresh_jobs(root, jobs, before)
        if env.get('PLASM_PROF'):
            profiles = {output.with_name('plasm_prof.bin') for _, output in paths}
            if len(profiles) != len(paths) or any(output in profiles for _, output in paths):
                raise ValueError('profiled jobs require distinct output directories and non-profile output names')
        row['timings'][phase] = round(time.monotonic() - mark, 3)
        phase, mark = 'run', time.monotonic()
        for path, output in paths:
            dispatch(path, output, env, timeout)
            row['jobs'] += 1
        row['timings'][phase] = round(time.monotonic() - mark, 3)
        phase, mark = 'check', time.monotonic()
        proc = subprocess.run(command + shlex.split(case.get('check', 'check')), cwd=root, env=env,
                              timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(proc.stdout, end='', flush=True)
        if proc.returncode < 0 or ('Traceback (most recent call last)' in proc.stdout
                                  and 'AssertionError' not in proc.stdout):
            raise RuntimeError(f'checker crashed (exit {proc.returncode})')
        row['status'] = 'FAIL' if proc.returncode or failed(proc.stdout) else 'PASS'
        row['check_exit'] = proc.returncode
    except (OSError, ValueError, struct.error, RuntimeError, subprocess.SubprocessError) as exc:
        row['error'] = f'{phase}: {exc}'
        print(row['error'], file=sys.stderr, flush=True)
    row['timings'][phase] = round(time.monotonic() - mark, 3)
    row['seconds'] = round(time.monotonic() - start, 3)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tests', nargs='*', help='case names or script paths; default: entire manifest')
    parser.add_argument('--manifest', type=Path, default=HERE / 'qwen4.json')
    parser.add_argument('--json', type=Path, default=Path('suite-results.json'))
    parser.add_argument('--timeout', type=int, default=600, help='seconds per command')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    base = args.manifest.resolve().parent
    try:
        cases = json.loads(args.manifest.read_text())
        selected = {}
        for test in args.tests or cases:
            if test in cases:
                selected[test] = cases[test]
                continue
            matches = {name: case for name, case in cases.items()
                       if (base / case['script']).resolve() == Path(test).resolve()
                       or case['script'].endswith('/' + test)}
            if not matches:
                parser.error(f'unknown test: {test}')
            selected.update(matches)
        if not selected:
            parser.error('no cases selected')
        for name, case in selected.items():
            if not case.get('script') or not case.get('jobs') or not isinstance(case['jobs'], dict):
                parser.error(f'{name}: expected job -> output mapping')
            if args.list:
                print(name, case['script'])
        if args.list:
            return 0
        env = environment()
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    args.json.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, case in selected.items():
        rows.append(run_case(name, case, base, env, args.timeout))
        counts = {status: sum(row['status'] == status for row in rows) for status in ['PASS', 'FAIL', 'ERROR']}
        args.json.write_text(json.dumps(dict(job=env['PLASM_SLURM_JOB'], counts=counts, results=rows), indent=2) + '\n')
    print(f'\n{"CASE":32} STATUS     JOBS   SECONDS')
    for row in rows:
        print(f"{row['name']:32} {row['status']:8} {row['jobs']:6} {row['seconds']:9.3f}")
    print('  '.join(f'{key}={value}' for key, value in counts.items()))
    return int(counts['PASS'] != len(rows))


if __name__ == '__main__':
    sys.exit(main())
