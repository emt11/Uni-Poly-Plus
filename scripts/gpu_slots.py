"""Linux advisory GPU slots shared by cooperating launches under one project.

Retain a lease through reap in the controller and pass the file descriptors to
the worker. A controller crash cannot free a live worker's slot. Closing the
last reference is the unlock. Never unlink slot files during use.
"""
from contextlib import ExitStack
import fcntl
from pathlib import Path
import re


class Reservation(ExitStack):
    def __init__(self):
        super().__init__()
        self.fds = []
        self.name = None

    def claim(self, directory, name, flag):
        handle = (directory/name).open('a')
        try:
            fcntl.flock(handle.fileno(),flag | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return False
        except BaseException:
            handle.close()
            raise
        self.enter_context(handle)
        self.fds.append(handle.fileno())
        self.name = name
        return True


def reserve(project, uuid, stage):
    """Return a lease or None before creating a job. Probes need exclusive access."""
    if not re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',uuid):
        raise ValueError('expected a physical GPU UUID')
    kind = {'probe':'probe','pt':'pt','ft':'downstream','test':'downstream','base':'downstream'}[stage]
    directory = Path(project).resolve()/'results'/'.gpu-slots'/uuid.lower()
    directory.mkdir(parents=True,exist_ok=True)
    lease = Reservation()
    try:
        probe = kind=='probe'
        if lease.claim(directory,'card',fcntl.LOCK_EX if probe else fcntl.LOCK_SH):
            if probe:
                return lease
            for i in range(2 if kind=='pt' else 4):
                if lease.claim(directory,f'{kind}-{i}',fcntl.LOCK_EX):
                    return lease
    except BaseException:
        lease.close()
        raise
    lease.close()
    return None
