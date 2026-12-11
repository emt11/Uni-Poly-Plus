"""Use the separately versioned project BASE workers without changing their recipe."""
import json
import os
import sys
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '20261028' or 'UNI_POLY_SEED_POLICY' in os.environ:
    # PYTHONHASHSEED takes effect only during interpreter initialization.
    env = dict(os.environ, PYTHONHASHSEED='20261028')
    env.pop('UNI_POLY_SEED_POLICY', None)
    os.execve(sys.executable, [sys.executable, '-B', *sys.argv], env)
sys.path.insert(0, str(Path.cwd()))
from scripts import ph_stability_worker as worker


if __name__ == '__main__':
    with Path(sys.argv[1]).open() as stream:
        job = json.load(stream)
    worker.GPU_UUID = job['gpu_uuid']
    if os.environ.get('CUDA_VISIBLE_DEVICES') != worker.GPU_UUID:
        raise RuntimeError('BASE CUDA UUID does not match job')
    # The original worker's compute contract verifies the logical CUDA UUID.
    # Its receipt labels the default card as 2, so record physical identity
    # separately in the dispatch ledger and final receipt.
    worker.run(job)
    path = Path(job['output'])/'consumption.json'
    final = json.loads(path.read_text())
    final['physical_gpu'] = job['physical_gpu']
    worker.write(path, final)
