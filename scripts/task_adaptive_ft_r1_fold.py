"""Run the shared BASE worker with a frozen task-adaptive assignment."""
import sys

from scripts.base_optimization_r1_fold import run
from scripts.task_adaptive_ft_r1_protocol import OUT, config, devices

if __name__ == '__main__':
    phase, name, task, fold = sys.argv[1:]
    run(phase, name, task, int(fold), out=OUT, configure=config, save_train=True, devices=devices())
