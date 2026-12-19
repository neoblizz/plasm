"""Check that empty and kernarg-load dispatches leave memory alone, unlike store."""

from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ktest'))
from ktest import Job, Kernarg
from ktime import read_profile


def main(mode):
    directory = HERE / 'jobs/dispatch'
    kernels = HERE.parents[1] / 'bench/build'
    job = Job()
    expected = []
    for name, grid in [('empty', 64), ('load', 4096), ('store', 1024)]:
        code = job.blob((kernels / f'k_{name}.bin').read_bytes())
        data = np.full(grid + 2, 0xfeedface, dtype=np.uint32)
        offset = job.buf(data)
        job.launch(code, Kernarg().ptr(offset + 4), grid, 64)
        if name == 'store':
            data[1:-1] = np.arange(grid, dtype=np.uint32)
        expected.append((name, offset, data))
    if mode == 'build':
        job.write(directory / 'job.bin')
        return
    if mode != 'check':
        raise SystemExit('expected build or check')
    records, durations = read_profile(directory / 'plasm_prof.bin')
    if len(records) != len(expected) or not np.all(durations > 0):
        raise SystemExit('incomplete dispatch profile')
    out = Job.read(directory / 'out.bin')
    for record, (name, offset, data) in zip(records, expected):
        if (record['grid'], record['block']) != (len(data) - 2, 64):
            raise SystemExit(f'{name}: wrong dispatch geometry')
        np.testing.assert_array_equal(Job.view(out, offset, np.uint32, len(data)), data, err_msg=name)
        print(f'{name}: dispatch and guarded output PASS')


if __name__ == '__main__':
    main(sys.argv[1])
