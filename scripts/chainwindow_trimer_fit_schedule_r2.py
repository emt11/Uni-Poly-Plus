"""Recover GPU2 admission across isolated PID namespaces without restarting FT."""

from pathlib import Path
import os
import shutil
import time

from scripts.chainwindow_trimer_fit import Controller, GIB, admissible, file_consumption, lock
from scripts.chainwindow_trimer_fit_audit import binding
from scripts.chainwindow_trimer_fit_registry import (
    ARMS, GPU_LOCK, GPU_UUID, MATERIALIZED, OUT, PLAN, ROOT, read, sha, write,
)
from src.training.glt_dual_runtime import require_tmux


class SlotController(Controller):
    def __init__(self, reg, locks):
        super().__init__(reg, locks)
        self.ledger['controller_revision'] = 'r2'
        self.ledger['controller_handover'] = str(OUT / 'handover.r2.json')

    def sample(self):
        super().sample()
        confirmed = 0
        for entry in self.ledger['attempts']:
            if entry['pid'] not in self.running:
                continue
            stats = file_consumption(entry)
            if stats.get('runtime', {}).get('actual', {}).get('env', {}).get('CUDA_VISIBLE_DEVICES') == GPU_UUID:
                confirmed += 1
        reservations = len(self.running) - confirmed
        self.resource.update(gpu_compute_contexts=len(self.inventory), local_confirmed_cuda=confirmed,
                             local_unconfirmed_reservations=reservations,
                             conservative_total_compute_slots=max(len(self.inventory), confirmed) + reservations)
        for process in self.inventory:
            process['attribution'] = ('local_process_group_verified' if process['group'] in self.running
                                      else 'unresolved_host_pid')

    def dispatch(self, phase):
        limit = self.reg['device']['max_ft_test']
        if (not admissible(self.resource, phase) or len(self.running) >= limit or
                self.resource['conservative_total_compute_slots'] >= limit or
                time.monotonic() - self.last_dispatch_at < 7):
            return
        if len(self.running) >= 2 and any(not self.ledger['accepted'][phase].get(
                f'{arm}/eea/fold0') for arm in ARMS):
            return
        observed = max((entry.get('consumption', {}).get('peak_cuda_reserved_bytes', 0)
                        for entry in self.ledger['attempts'] if entry['stage'] == phase), default=0)
        if self.resource['gpu_free'] < max(12 * GIB, int(observed * 1.35) + 2 * GIB):
            return
        attempted = {entry['unit'] for entry in self.ledger['attempts'] if entry['stage'] == phase}
        pending = next((unit for unit in self.order if unit not in attempted), None)
        if pending is not None:
            self.launch(phase, pending)


def main():
    require_tmux()
    with lock(OUT / 'writer.lock') as writer, lock(GPU_LOCK) as device:
        reg = read(OUT / 'registration.json')
        receipt = read(OUT / 'preflight.json')
        inherited = read(OUT / 'jobs.json')
        source = read(OUT / 'source_snapshot.json')
        predecessor_exit = (OUT / 'controller.exit').read_text().strip()
        if ((receipt['registration_sha256'], receipt['inputs_sha256'], receipt['formal_registration_sha256']) !=
                (sha(OUT / 'registration.json'), sha(MATERIALIZED / 'manifest.json'),
                 binding(reg)['formal_registration_sha256']) or
                not receipt['passed'] or not predecessor_exit.endswith('\t1')):
            raise ValueError('successful CPU and controlled r1 exit receipts are required')
        if any(sha(ROOT / path) != digest for path, digest in source.items()):
            raise ValueError('r2 admission requires all original worker and scientific sources unchanged')
        if any(entry.get('exit') != 0 for entry in inherited['attempts']):
            raise ValueError('r2 may only take ownership from already accepted, successfully exited workers')
        path = Path(__file__).resolve()
        archive = OUT / 'source.r2' / path.relative_to(ROOT)
        archive.parent.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(path, archive)
        if sha(path) != sha(archive):
            raise ValueError('admission source changed during source snapshot')
        write(OUT / 'handover.r2.json', dict(
            plan=PLAN, inherited_controller_exit=predecessor_exit, predecessor_started=inherited['started'],
            r2_activated=time.time(), r2_pid=os.getpid(), scheduler_sha256=sha(archive),
            registration_sha256=receipt['registration_sha256'], inputs_sha256=receipt['inputs_sha256'],
            accepted_before_takeover={stage: len(jobs) for stage, jobs in inherited['accepted'].items()},
            gpu_rule='count every physical GPU 2 compute context and every pending local reservation; PIDs without verified local process groups remain unresolved',
        ))
        return SlotController(reg, (writer, device)).run()


if __name__ == '__main__':
    raise SystemExit(main())
