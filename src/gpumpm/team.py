"""Run recorded Warp launches on several CPU threads. Warp's own CPU backend uses one."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).with_name("libteam.so")       # built from team.f90


def cores_by_memory():
    """OpenMP places for the cores of this process, those next to the same memory side by side."""
    allowed, places = os.sched_getaffinity(0), []
    for node in sorted(Path("/sys/devices/system/node").glob("node[0-9]*"), key=lambda p: int(p.name[4:])):
        for span in filter(None, (node / "cpulist").read_text().strip().split(",")):
            low, _, high = span.partition("-")
            places += [c for c in range(int(low), int(high or low) + 1) if c in allowed]
    return ",".join(f"{{{c}}}" for c in places)


class Team:
    """A plan is a list of stages. A stage holds one list of recorded launches per thread.

    Threads wait for each other after every stage. The OpenMP library is used when it has been
    built. Python threads are the fallback. They cost about 20 microseconds per thread and stage.
    """

    def __init__(self, threads):
        self.threads = threads
        self._library = None
        if LIBRARY.exists():
            os.environ.setdefault("OMP_PLACES", cores_by_memory())      # read when the library loads
            os.environ.setdefault("OMP_PROC_BIND", "spread")
            self._library = ctypes.CDLL(str(LIBRARY))
        self._pool = None if self._library else ThreadPoolExecutor(threads)

    def plan(self, stages):
        stages = [s + [[]] * (self.threads - len(s)) for s in stages]
        if not self._library:
            return stages
        launches = [launch for stage in stages for tasks in stage for launch in tasks]
        counts = np.array([[len(tasks) for tasks in stage] for stage in stages])
        ends = np.cumsum(counts.ravel()).reshape(counts.shape)
        first = np.column_stack([ends[:, 0] - counts[:, 0], ends]).astype(np.int32)
        args = []
        for launch in launches:                     # the argument struct that a Warp CPU kernel expects
            values = launch.params[1:]
            struct = type("Args", (ctypes.Structure,), {"_fields_": [(f"a{i}", type(v)) for i, v in enumerate(values)]})
            args.append(struct(*values))
        pointers = [(ctypes.c_void_p * len(launches))(*p) for p in (
            [ctypes.cast(launch.hooks.forward, ctypes.c_void_p).value for launch in launches],
            [ctypes.addressof(launch.params[0]) for launch in launches],
            [ctypes.addressof(a) for a in args])]
        return first, pointers, (launches, args)    # the last entry keeps the memory alive

    def run(self, plan, steps=1, status=None):
        """Repeat the plan. Stops after a step that left a non-zero in the int32 CPU array `status`.

        Returns the number of steps done.
        """
        flags = np.zeros(1, np.int32) if status is None else status.numpy().ravel()     # a view, not a copy
        if self._library:
            first, pointers, _ = plan
            done = self._library.gpumpm_run(steps, len(first), self.threads, first.ctypes.data_as(ctypes.c_void_p),
                                            *pointers, len(flags), flags.ctypes.data_as(ctypes.c_void_p))
            if done < 0:
                raise RuntimeError(f"OpenMP gave fewer than the {self.threads} threads asked for. Check "
                                   "OMP_THREAD_LIMIT and OMP_DYNAMIC, or ask for fewer threads. No step was taken.")
            return done
        for step in range(steps):
            for stage in plan:
                list(self._pool.map(lambda tasks: [launch.launch() for launch in tasks], stage))
            if flags.any():
                return step + 1
        return steps
