"""Run the specimens of a study, each in a process of its own.

Every specimen is analysed in a **fresh process**:

* the process gets its own CUDA session, and when it ends the operating system
  releases all of its GPU and host memory - nothing can leak or stay locked
  from one specimen to the next;
* a GPU session that stops responding (or a crash inside a GPU driver) affects
  one specimen only; the next one starts clean;
* with several GPUs every worker is bound to one GPU (through
  CUDA_VISIBLE_DEVICES, set before any GPU library is loaded), so N GPUs
  analyse N specimens at the same time.

The scheduling process itself never touches a GPU.
"""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from pathlib import Path

log = logging.getLogger("bonecanalnet")


def _quiet():
    """The worker writes to the log file of its specimen only."""
    import sys
    import warnings
    warnings.filterwarnings("ignore")
    sys.stdout = sys.stderr = open(os.devnull, "w")      # progress bars and prints of libraries
    logging.getLogger("bonecanalnet").propagate = False
    for name in ("porespy", "numba", "matplotlib", "pyvista"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _child(conn, job, gpu, quiet):
    """Entry point of a worker process: analyse one specimen and report."""
    if gpu is not None:
        if not os.environ.get("BONECANALNET_SIMULATE_GPU"):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)      # before CuPy is imported: the only GPU this process sees
        os.environ["BONECANALNET_GPU"] = str(gpu)              # its real number, for the log
    if quiet:
        _quiet()
    if os.environ.get("BONECANALNET_TEST_CRASH") == job[3] and job[2].get("device", "auto") != "cpu":
        os._exit(3)                                            # test hook: a worker that dies like a crashed GPU driver
    from .cli import _run_one
    try:
        res = _run_one(job)
    except BaseException as e:                                 # _run_one does not raise; a safety net
        res = (job[3], "failed", f"{type(e).__name__}: {e}"[:300], "")
    try:
        conn.send(res)
        conn.close()
    finally:
        logging.shutdown()
        if job[2].get("device", "auto") != "cpu":
            os._exit(0)         # skip the exit handlers of the CUDA libraries; the system frees the GPU session and memory


def _from_files(job, since):
    """The result of a finished analysis, read from its output folder - used
    if a worker completed but its answer did not arrive."""
    out = Path(job[1])
    try:
        if (out / "run.json").stat().st_mtime < since:
            return None
        import pandas as pd
        bones = pd.read_csv(out / "summary.csv").bone
        return job[3], "ok", "", ";".join(str(b) for b in bones if b != "all")
    except Exception:
        return None


def _spawn(ctx, job, gpu, quiet):
    """Run one job in a new process.  Returns (result or None, exit code)."""
    since = time.time() - 1
    a, b = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child, args=(b, job, gpu, quiet))
    p.start()
    b.close()
    try:
        res = a.recv()
    except (EOFError, OSError):
        res = None
    p.join()
    if res is None and p.exitcode == 0:
        res = _from_files(job, since)
    return res, p.exitcode


def last_step(run_log) -> str:
    """The last step written to a specimen's run.log, e.g. "femur: skeleton".."""
    try:
        with open(run_log, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(f.tell() - 3000, 0))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return "starting"
    for line in reversed(lines):
        p = line.split(" INFO ", 1)
        if len(p) == 2 and p[1].startswith("["):
            bone, _, rest = p[1][1:].partition("] ")
            step = rest.split("  ")[0].strip()
            return step if bone == "-" else f"{bone}: {step}"
    return "starting"


def run_jobs(jobs, workers=1, gpus=None, quiet=False, on_event=None, poll=2.0):
    """Analyse ``jobs`` = [(volume, out_dir, config_dict, specimen), ...].

    workers   processes at the same time
    gpus      GPU ids (as for CUDA_VISIBLE_DEVICES) shared round-robin by the
              workers; None or []: no GPU assignment (the config decides)
    on_event  callable(kind, info): kind "start" / "done" (info: specimen,
              gpu, result, running) and "poll" (info: running = {specimen:
              (gpu, last step)}), called from the calling thread's helpers

    A specimen whose process dies (or cannot get its GPU) is started once more
    on the GPU and, if that fails too, once on the CPU - the study always gets
    its specimen.  Returns [(specimen, status, message, bones), ...]."""
    import multiprocessing as mp
    from concurrent.futures import ThreadPoolExecutor
    ctx = mp.get_context("spawn")            # a clean interpreter: no inherited CUDA state, the same on Windows and Linux
    workers = max(1, min(int(workers), len(jobs) or 1))
    gpus = [str(g) for g in (gpus or [])]
    slots = queue.Queue()
    for i in range(workers):
        slots.put(gpus[i % len(gpus)] if gpus else None)
    running, lock = {}, threading.Lock()

    def emit(kind, **info):
        if on_event is not None:
            try:
                on_event(kind, info)
            except Exception:
                pass

    def one(job):
        gpu = slots.get()
        spec = job[3]
        try:
            with lock:
                running[spec] = (gpu, str(Path(job[1]) / "run.log"))
            emit("start", specimen=spec, gpu=gpu)
            uses_gpu = str(job[2].get("device", "auto")).lower() != "cpu"
            attempts = [(job, gpu)]
            if uses_gpu:
                attempts += [(job, gpu), ((job[0], job[1], dict(job[2], device="cpu"), job[3]), None)]
            res = None
            for k, (j, g) in enumerate(attempts):
                res, code = _spawn(ctx, j, g, quiet)
                lost = res is None
                no_gpu = (not lost) and res[1] == "failed" and "GPU requested" in res[2]
                if not (lost or no_gpu):
                    if k:
                        res = (res[0], res[1], (res[2] + " " if res[2] else "") +
                               ("[second attempt]" if k == 1 else "[analysed on the CPU after two failed attempts on the GPU]"), res[3])
                    break
                why = f"its process ended unexpectedly (exit code {code})" if lost else res[2]
                nxt = "" if k == len(attempts) - 1 else (" - started again" if k == 0 and uses_gpu else " - started again on the CPU")
                log.warning("specimen %s: %s%s", spec, why, nxt)
                if lost:
                    res = (spec, "failed", why, "")
                if k < len(attempts) - 1:
                    time.sleep(5 if not os.environ.get("BONECANALNET_SIMULATE_GPU") else 0)
            return res, gpu
        finally:
            with lock:
                running.pop(spec, None)
            slots.put(gpu)

    def status():
        with lock:
            return {s: (g, last_step(p)) for s, (g, p) in running.items()}

    out = []
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        pending = set(futs)
        while pending:
            done = {f for f in pending if f.done()}
            for f in done:
                res, gpu = f.result()
                out.append(res)
                emit("done", specimen=res[0], gpu=gpu, result=res)
            pending -= done
            if pending:
                emit("poll", running=status())
                time.sleep(poll)
    order = {j[3]: i for i, j in enumerate(jobs)}
    return sorted(out, key=lambda r: order.get(r[0], 0))
