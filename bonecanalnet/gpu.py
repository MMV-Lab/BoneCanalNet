"""GPU utilities: which GPUs there are, whether they work, and a check that the
GPU code path gives the same results as the CPU on *this* machine.

    bonecanalnet gpu-check            # all GPUs
    bonecanalnet gpu-check --gpus 0,1 --size 600

None of the functions here creates a CUDA session in the calling process: the
GPUs are queried through ``nvidia-smi`` or in short-lived child processes, so
a study scheduler never holds GPU memory itself.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

_PROBE = r"""
import json, sys
out = {"ok": False}
try:
    import cupy as cp
    out["cupy"] = cp.__version__
    try:
        import cucim
        out["cucim"] = cucim.__version__
    except Exception:
        out["cucim"] = None
    n = cp.cuda.runtime.getDeviceCount()
    devs = []
    for i in range(n):
        d = {"index": i}
        try:
            with cp.cuda.Device(i):
                free, total = cp.cuda.Device(i).mem_info
                d.update(free_gb=round(free / 2**30, 2), total_gb=round(total / 2**30, 2),
                         ok=int(cp.arange(4, dtype=cp.int32).sum()) == 6)
        except Exception as e:
            d.update(ok=False, error=f"{type(e).__name__}: {e}"[:200])
        devs.append(d)
    out.update(ok=any(d.get("ok") for d in devs), devices=devs)
except Exception as e:
    out["error"] = f"{type(e).__name__}: {e}"[:300]
print("BCN_PROBE " + json.dumps(out))
"""


def _simulated():
    """Test hook: BONECANALNET_SIMULATE_GPU="n=2,free_gb=1.5" -> a list of simulated GPUs."""
    sim = os.environ.get("BONECANALNET_SIMULATE_GPU")
    if not sim:
        return None
    kw = dict(p.split("=") for p in sim.split(",") if "=" in p)
    n, free = int(kw.get("n", 1)), float(kw.get("free_gb", 8.0))
    return [{"id": str(i), "name": "simulated GPU", "total_gb": free, "free_gb": free, "ok": True} for i in range(n)]


def probe(timeout=180) -> dict:
    """Import CuPy in a child process and try every visible GPU.
    {"ok", "cupy", "cucim", "devices": [{"index", "free_gb", "total_gb", "ok"}], "error"}"""
    sim = _simulated()
    if sim is not None:
        return {"ok": True, "cupy": "simulated", "cucim": None,
                "devices": [{"index": i, "free_gb": g["free_gb"], "total_gb": g["total_gb"], "ok": True} for i, g in enumerate(sim)]}
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=timeout)
        for line in (r.stdout or "").splitlines():
            if line.startswith("BCN_PROBE "):
                return json.loads(line[len("BCN_PROBE "):])
        return {"ok": False, "error": ((r.stderr or "").strip().splitlines() or ["no answer from the GPU probe"])[-1][:300]}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}


def _smi():
    """GPUs according to nvidia-smi (all GPUs of the machine), or None."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return None
        out = []
        for line in r.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 6:
                continue

            def num(x):
                try:
                    return float(x)
                except ValueError:
                    return float("nan")
            out.append({"id": p[0], "uuid": p[1], "name": p[2], "total_gb": round(num(p[3]) / 1024, 2),
                        "free_gb": round(num(p[4]) / 1024, 2), "utilization": num(p[5])})
        return out or None
    except Exception:
        return None


def list_gpus() -> list:
    """The GPUs this process may use: [{"id", "name", "total_gb", "free_gb"}].
    ``id`` is what a worker puts into CUDA_VISIBLE_DEVICES.  An existing
    CUDA_VISIBLE_DEVICES restricts and orders the list."""
    sim = _simulated()
    if sim is not None:
        return sim
    smi = _smi()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if smi is not None:
        if vis is None:
            return smi
        out = []
        for tok in [t.strip() for t in vis.split(",") if t.strip()]:
            hit = [g for g in smi if g["id"] == tok or g["uuid"] == tok or g["uuid"].startswith(tok)]
            out.append(dict(hit[0], id=tok) if hit else {"id": tok, "name": "GPU", "total_gb": float("nan"), "free_gb": float("nan")})
        return out
    p = probe()                                           # no nvidia-smi: ask CuPy in a child process
    if not p.get("devices"):
        return []
    toks = [t.strip() for t in vis.split(",") if t.strip()] if vis else None
    return [{"id": toks[d["index"]] if toks and d["index"] < len(toks) else str(d["index"]), "name": "GPU",
             "total_gb": d.get("total_gb", float("nan")), "free_gb": d.get("free_gb", float("nan"))} for d in p["devices"]]


def select(spec="all") -> list:
    """GPU ids to use.  spec: "all", one id, a list of ids or "0,2"."""
    gpus = list_gpus()
    if spec is None or (isinstance(spec, str) and spec.strip().lower() in ("all", "auto", "")):
        return gpus
    want = [s.strip() for s in spec.split(",")] if isinstance(spec, str) else [str(s) for s in (spec if isinstance(spec, (list, tuple)) else [spec])]
    known = {g["id"]: g for g in gpus}
    missing = [w for w in want if w not in known]
    if missing:
        raise ValueError(f"GPU(s) {', '.join(missing)} not found (available: {', '.join(known) or 'none'})")
    return [known[w] for w in want]


# ----------------------------------------------------------------------------- gpu-check
def _test_volume(shape, seed=0):
    """A porous structure: smooth random field -> 'bone' with pores of several sizes."""
    import numpy as np
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    small = tuple(max(s // 4, 4) for s in shape)
    f = ndi.gaussian_filter(rng.standard_normal(small).astype(np.float32), 2.0)
    f = ndi.zoom(f, [s / t for s, t in zip(shape, small)], order=1)[:shape[0], :shape[1], :shape[2]]
    if f.shape != tuple(shape):
        f = np.pad(f, [(0, s - t) for s, t in zip(shape, f.shape)], mode="edge")
    return f > np.quantile(f, 0.5)


def check_one(size=400, cap=12.0, radius=6.0, simulate=False, cfg=None) -> dict:
    """Run the distance-based operations of the pipeline on the GPU and on the
    CPU (in this process, on the GPU visible to it) and compare the results."""
    import numpy as np
    from .backend import Backend
    from .config import Config
    cfg = cfg or Config()
    cfg.device = "gpu"
    cfg.gpu_tile = 256              # small tiles, so that every test block is cut into several tiles
    res = {"gpu": os.environ.get("BONECANALNET_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES") or "0", "tests": [], "ok": False}
    try:
        if simulate:
            from .gpusim import FakeCuPy, simulated_backend
            g = simulated_backend(FakeCuPy(free_gb=2.0), gpu_tile=128)
        else:
            g = Backend.from_config(cfg)
    except Exception as e:
        res["error"] = str(e)[:400]
        return res
    c = Backend("cpu", cfg.threads)
    mem = g.gpu_memory()
    res.update(device=g.gpu_name, edt=g.gpu_edt, kernel=g._lt_kernel is not None, free_gb=round(mem[0] / 2**30, 2) if mem else None,
               total_gb=round(mem[1] / 2**30, 2) if mem else None)
    # the third shape is the kind of block that crashed the GPU distance transform before version 1.3:
    # a slab with one side above 1290 voxels.  It is now cut into tiles.
    # The last block is processed with the largest tiles the free memory allows (the setting of a real run).
    shapes = [(size, size, size), (size // 2, size, size + size // 3), (48, 1408, 256), (560, 600, 640)]
    if simulate:
        shapes = [(96, 96, 96), (48, 96, 130), (24, 1408, 64), (80, 90, 100)]
        cap, radius = 5.0, 3.0
    g_small = g

    def timed(f):
        t = time.perf_counter()
        out = f()
        return out, time.perf_counter() - t

    all_ok = True
    for k, shape in enumerate(shapes):
        if k == len(shapes) - 1:                       # full-size tiles
            g_small.close()
            cfg.gpu_tile = "auto"
            try:
                g = simulated_backend(FakeCuPy(free_gb=2.0), gpu_tile=128) if simulate else Backend.from_config(cfg)
            except Exception as e:
                res["tests"].append({"shape": "x".join(map(str, shape)), "operation": "largest tiles", "ok": False, "on_gpu": False,
                                     "error": str(e)[:200]})
                all_ok = False
                break
        m = _test_volume(shape, seed=len(res["tests"]))
        free = m | _test_volume(shape, seed=11)
        at = _test_volume(shape, seed=5) & m
        ops = [("closing (morphology)", lambda b: b.closing(m, radius), "exact"),
               ("erosion (morphology)", lambda b: b.erode(m, radius), "exact"),
               ("capped distance", lambda b: b.capped_edt_sparse(m, at, 2 * cap), "float"),
               ("local thickness", lambda b: b.local_thickness_sparse(m, free=free, cap=cap), "float")]
        for name, f, kind in ops:
            row = {"shape": "x".join(map(str, shape)), "operation": name}
            try:
                before = dict(g.stats)
                a, tg = timed(lambda: f(g))
                b, tc = timed(lambda: f(c))
                dg, dc = g.stats["gpu_voxels"] - before["gpu_voxels"], g.stats["cpu_voxels"] - before["cpu_voxels"]
                share = dg / (dg + dc) if dg + dc else 0.0
                on_gpu = share > 0                  # how much runs on the GPU is a matter of block size and radius, not of correctness
                if kind == "exact":
                    diff = float((a != b).mean())
                    ok = diff <= 1e-5                       # voxels exactly at the radius may round differently
                    row.update(differing_fraction=diff)
                else:
                    diff = float(np.abs(a - b).max()) if a.size else 0.0
                    ok = a.shape == b.shape and diff <= 2e-3
                    row.update(max_difference_voxels=diff)
                row.update(ok=bool(ok), on_gpu=bool(on_gpu), gpu_share=round(share, 3), gpu_seconds=round(tg, 2), cpu_seconds=round(tc, 2))
            except Exception as e:
                row.update(ok=False, on_gpu=False, error=f"{type(e).__name__}: {e}"[:200])
            all_ok &= row["ok"] and row["on_gpu"]
            res["tests"].append(row)
    d, d0 = g.describe(), g_small.describe()
    reasons = dict(d0.get("cpu_reasons") or {})
    for key, v in (d.get("cpu_reasons") or {}).items():
        if g is not g_small:
            reasons[key] = reasons.get(key, 0) + v
    lost = g.gpu_disabled or g_small.gpu_disabled
    res.update(ok=bool(all_ok and lost is None), gpu_disabled=lost, tile_side=max(d.get("gpu_tile_side") or 0, d0.get("gpu_tile_side") or 0),
               peak_gb=max(d.get("gpu_peak_gb") or 0, d0.get("gpu_peak_gb") or 0),
               oom_retries=(d.get("gpu_oom_retries") or 0) + ((d0.get("gpu_oom_retries") or 0) if g is not g_small else 0),
               cpu_reasons=reasons, threads=c.threads)
    g.close()
    return res


def _check_child(conn, gpu, size, simulate):
    if gpu is not None and not simulate:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if gpu is not None:
        os.environ["BONECANALNET_GPU"] = str(gpu)
    import logging
    logging.getLogger("bonecanalnet").setLevel(logging.WARNING)
    try:
        res = check_one(size=size, simulate=simulate)
    except Exception as e:
        res = {"gpu": str(gpu), "ok": False, "error": f"{type(e).__name__}: {e}"[:400], "tests": []}
    conn.send(res)
    conn.close()
    os._exit(0)                 # no exit handlers of the CUDA libraries; the system releases the GPU


def check(gpus="all", size=400, simulate=False, out=None, echo=print) -> dict:
    """Check every selected GPU in a process of its own (as the study does),
    all at the same time if there are several.  Returns and prints a summary."""
    import multiprocessing as mp
    from . import __version__
    if simulate:
        os.environ.setdefault("BONECANALNET_SIMULATE_GPU", "n=2,free_gb=2")
    pr = probe()
    devs = select(gpus) if pr.get("ok") else []
    echo(f"BoneCanalNet {__version__} - GPU check")
    echo(f"  CuPy {pr.get('cupy') or 'not usable'}" + (f" | cuCIM {pr['cucim']}" if pr.get("cucim") else " | cuCIM not installed (CuPy's own distance transform is used)"))
    if not pr.get("ok"):
        echo(f"  no usable GPU: {pr.get('error') or 'no CUDA device answered'}")
        echo("  -> install CuPy for your CUDA version (e.g. pip install cupy-cuda12x) and update the NVIDIA driver")
        return {"ok": False, "probe": pr, "gpus": []}
    for g in devs:
        echo(f"  GPU {g['id']}: {g['name']}, {g['free_gb']:.1f} of {g['total_gb']:.1f} GB free")
    ctx = mp.get_context("spawn")
    procs = []
    for g in devs:
        a, b = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_check_child, args=(b, g["id"], size, simulate))
        p.start()
        b.close()
        procs.append((g, p, a))
    results = []
    for g, p, a in procs:
        try:
            r = a.recv()
        except EOFError:
            r = None
        p.join()
        if r is None:
            r = {"gpu": g["id"], "ok": False, "tests": [], "error": f"the test process ended unexpectedly (exit code {p.exitcode})"}
        results.append(r)
    ok = bool(results) and all(r["ok"] for r in results)
    for r in results:
        echo("")
        echo(f"GPU {r['gpu']}: " + ("PASSED" if r["ok"] else "FAILED") + (f" - {r['error']}" if r.get("error") else ""))
        if r.get("tests"):
            echo(f"  distance transform: {r.get('edt')} | local thickness: {'compiled kernel' if r.get('kernel') else 'array formulation (slower)'} | "
                 f"tiles up to {r.get('tile_side')} voxels | peak GPU memory {r.get('peak_gb')} GB | out-of-memory retries {r.get('oom_retries')}")
            echo(f"  {'block':<15}{'operation':<24}{'result':<12}{'difference':<22}{'on GPU':>8}{'GPU s':>8}{'CPU s':>8}")
            for t in r["tests"]:
                if "error" in t:
                    echo(f"  {t['shape']:<15}{t['operation']:<24}{'ERROR':<12}{t['error']}")
                    continue
                d = f"{t['differing_fraction']:.1e} of voxels" if "differing_fraction" in t else f"{t['max_difference_voxels']:.1e} voxels"
                state = "ok" if t["ok"] and t["on_gpu"] else ("CPU only" if t["ok"] else "DIFFERENT")
                echo(f"  {t['shape']:<15}{t['operation']:<24}{state:<12}{d:<22}{100 * t['gpu_share']:>7.0f}%{t['gpu_seconds']:>8.2f}{t['cpu_seconds']:>8.2f}")
            if r.get("cpu_reasons"):
                echo("  parts done on the CPU: " + ", ".join(f"{k} ({v}x)" for k, v in r["cpu_reasons"].items()))
            if r.get("gpu_disabled"):
                echo(f"  the GPU session was lost: {r['gpu_disabled']}")
    echo("")
    echo("RESULT: " + ("the GPU path reproduces the CPU results on this machine - use device: gpu" if ok else
                       "the GPU path is NOT validated on this machine - use device: cpu and send this output to the developers"))
    if ok:
        echo("(CPU seconds use all cores of this machine: compare the two columns to see what the GPU gains here.)")
    summary = {"ok": ok, "version": __version__, "probe": pr, "gpus": results}
    if out:
        from pathlib import Path
        Path(out).write_text(json.dumps(summary, indent=1), encoding="utf-8")
        echo(f"details written to {out}")
    return summary
