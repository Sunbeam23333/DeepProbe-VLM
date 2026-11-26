#!/usr/bin/env python3
"""Finite parity worker with pinned inputs and durable startup/exit receipts."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2); handle.write('\n')
        handle.flush(); os.fsync(handle.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--request-sha256', required=True)
    args = parser.parse_args()
    root = args.root
    request_path = root / 'REQUEST.json'
    # Fail to container stderr before touching any directory if a stale mount
    # exposed a different request. The caller also archives container status.
    if hashlib.sha256(request_path.read_bytes()).hexdigest() != args.request_sha256:
        raise RuntimeError('mounted request SHA mismatch; refuse all writes')
    request = json.loads(request_path.read_text())
    for row in request['diagnostic_sources'] + request['candidate_source_files']:
        path = Path(row['path'])
        if not path.is_absolute():
            path = root / 'src/deepprobe_vlm' / path
        if path.stat().st_size != row['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise RuntimeError('mounted source pin mismatch: ' + str(path))
    write(root / 'BOOTSTRAP_START.json', {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'pid': os.getpid(), 'uid': os.getuid(), 'request_sha256': args.request_sha256,
          'pod_uid': os.environ.get('DP_POD_UID'), 'root': str(root), 'source_pins_verified': True})
    Path('/deepprobe-scratch/tmp').mkdir(exist_ok=True)
    status, phase, error = 1, 'gpu-tests', None
    try:
        env = dict(os.environ, DEEPPROBE_TEST_TRITON_POOL='1')
        tests = [str(root/'tests/test_cuda_pool.py')]
        if request.get('norm_regression_fixture'):
            env['DEEPPROBE_NORM_FIXTURE'] = request['norm_regression_fixture']['path']
            tests.append(str(root/'tests/test_partitioned_recompute.py'))
        with (root/'gpu-tests.stdout').open('xb') as out, (root/'gpu-tests.stderr').open('xb') as err:
            test = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', *tests],
                                  env=env, stdout=out, stderr=err, timeout=300)
        write(root/'GPU_TEST_EXIT.json', {'exit_code': test.returncode})
        if test.returncode:
            raise RuntimeError('GPU exact pooling regression failed')
        phase = 'full-model-parity'
        with (root/'stdout.log').open('xb') as out, (root/'stderr.log').open('xb') as err:
            run = subprocess.run([sys.executable, '-B', str(root/'diagnose_frozen_parity.py'),
                                  '--request', str(request_path), '--request-sha256', args.request_sha256,
                                  '--output', str(root/'output')], stdout=out, stderr=err, timeout=3000)
        status = run.returncode
    except BaseException:
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
    finally:
        write(root/'JOB_EXIT.json', {'exit_code': status, 'phase': phase, 'error': error,
              'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    return status


if __name__ == '__main__':
    raise SystemExit(main())
