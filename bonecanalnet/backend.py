"""CPU / GPU compute backend.

All heavy voxel operations of the pipeline are expressed with three
primitives - Euclidean distance transform (EDT), 3x3x3 neighbourhood maxima
and array arithmetic - so they can run either on the CPU (multi-threaded
``edt`` package, NumPy) or on a CUDA GPU (CuPy / cuCIM) with the same code.

``Backend.edt``      exact EDT (multi-threaded on CPU, PBA+ on GPU)
``Backend.dilate``   binary dilation / erosion / opening / closing by a ball,
                     implemented by thresholding EDTs (cost independent of r)
``Backend.local_thickness``  Hildebrand-Ruegsegger local thickness with the
                     fast algorithm of Dahl & Dahl (CVPRW 2023), slab-wise so
                     the memory (and GPU memory) footprint is bounded.

GPU work is organised so that it stays inside the limits of the GPU distance
transform of CuPy/cuCIM (see ``GPU_EDT_MAX_SIDE``) and of the memory that is
free on the card *at that moment*:

* distance-based operations are evaluated on near-cubic tiles with a halo; the
  tile side is chosen from the free GPU memory before every operation, so the
  analysis shares a card with other programs;
* running out of GPU memory makes that operation use smaller tiles (and only
  if the smallest do not fit, the CPU) - it never switches the GPU off;
* GPU memory is given back after every operation;
* if the CUDA session itself stops responding, the rest of that scan runs on
  the CPU; the next scan starts in a new process with a new session.
``Backend.stats`` records how much of the work ran on the GPU.
"""
from __future__ import annotations

import logging
import os
import sys
import time

import numpy as np
import edt as _edt

log = logging.getLogger("bonecanalnet")

_W = np.array([np.sqrt(6), np.sqrt(3), np.sqrt(2)], dtype=np.float32)
_W /= _W.sum()


def _shift_max(xp, vol, offsets):
    """max over a set of neighbour offsets (and the voxel itself)."""
    out = vol.copy()
    d, r, c = vol.shape
    for dz, dy, dx in offsets:
        src = (slice(max(dz, 0), d + min(dz, 0)), slice(max(dy, 0), r + min(dy, 0)),
               slice(max(dx, 0), c + min(dx, 0)))
        dst = (slice(max(-dz, 0), d + min(-dz, 0)), slice(max(-dy, 0), r + min(-dy, 0)),
               slice(max(-dx, 0), c + min(-dx, 0)))
        xp.maximum(out[dst], vol[src], out=out[dst])
    return out


_OFF = {1: [], 2: [], 3: []}
for _dz in (-1, 0, 1):
    for _dy in (-1, 0, 1):
        for _dx in (-1, 0, 1):
            _n = abs(_dz) + abs(_dy) + abs(_dx)
            if _n:
                _OFF[_n].append((_dz, _dy, _dx))


def _dilate_unit_ball(xp, vol):
    """Grey dilation with an approximated unit ball (Dahl & Dahl 2023):
    weighted mean of the maxima over the face-, edge- and corner-neighbours."""
    out = _shift_max(xp, vol, _OFF[1]) * _W[0]
    out += _shift_max(xp, vol, _OFF[2]) * _W[1]
    out += _shift_max(xp, vol, _OFF[3]) * _W[2]
    return out


def _lt_core(xp, dist, n_iter=None):
    """Local thickness (radius) from a distance map."""
    out = dist
    rmax = int(float(out.max())) if n_iter is None else n_iter
    for r in range(rmax):
        temp = _dilate_unit_ball(xp, out)
        change = out > r
        out = xp.where(change, temp, out)
        del temp, change
    return out


try:                                    # multi-threaded CPU kernel (numba ships with skan)
    import numba as _nb

    @_nb.njit(parallel=True, cache=True)
    def _lt_core_numba(out, n_iter, w0, w1, w2):   # pragma: no cover - compiled
        """Same recursion as ``_lt_core`` but visiting only the voxels that can
        still change (value > r) and using all cores.  In a pore space that
        fills a few percent of its bounding box this is far faster than the
        whole-array formulation."""
        nz, ny, nx = out.shape
        tmp = out.copy()
        for r in range(n_iter):
            for z in _nb.prange(nz):
                for y in range(ny):
                    for x in range(nx):
                        v = out[z, y, x]
                        if v <= r:
                            continue
                        m6 = v
                        m12 = v
                        m8 = v
                        for dz in range(-1, 2):
                            zz = z + dz
                            if zz < 0 or zz >= nz:
                                continue
                            for dy in range(-1, 2):
                                yy = y + dy
                                if yy < 0 or yy >= ny:
                                    continue
                                for dx in range(-1, 2):
                                    xx = x + dx
                                    if xx < 0 or xx >= nx:
                                        continue
                                    k = abs(dz) + abs(dy) + abs(dx)
                                    if k == 0:
                                        continue
                                    u = out[zz, yy, xx]
                                    if k == 1:
                                        if u > m6:
                                            m6 = u
                                    elif k == 2:
                                        if u > m12:
                                            m12 = u
                                    elif u > m8:
                                        m8 = u
                        tmp[z, y, x] = w0 * m6 + w1 * m12 + w2 * m8
            for z in _nb.prange(nz):
                for y in range(ny):
                    for x in range(nx):
                        if out[z, y, x] > r:
                            out[z, y, x] = tmp[z, y, x]
        return out

    @_nb.njit(parallel=True, cache=True)
    def _lt_step_numba(src, dst, r, w0, w1, w2):   # pragma: no cover - compiled
        """One iteration, written like the GPU kernel (source and destination
        buffers) - the stand-in for that kernel in the simulated GPU."""
        nz, ny, nx = src.shape
        for z in _nb.prange(nz):
            for y in range(ny):
                for x in range(nx):
                    v = src[z, y, x]
                    if v <= r:
                        dst[z, y, x] = v
                        continue
                    m6 = v
                    m12 = v
                    m8 = v
                    for dz in range(-1, 2):
                        zz = z + dz
                        if zz < 0 or zz >= nz:
                            continue
                        for dy in range(-1, 2):
                            yy = y + dy
                            if yy < 0 or yy >= ny:
                                continue
                            for dx in range(-1, 2):
                                xx = x + dx
                                if xx < 0 or xx >= nx:
                                    continue
                                k = abs(dz) + abs(dy) + abs(dx)
                                if k == 0:
                                    continue
                                u = src[zz, yy, xx]
                                if k == 1:
                                    if u > m6:
                                        m6 = u
                                elif k == 2:
                                    if u > m12:
                                        m12 = u
                                elif u > m8:
                                    m8 = u
                    dst[z, y, x] = w0 * m6 + w1 * m12 + w2 * m8
except Exception:                       # pragma: no cover
    _lt_core_numba = _lt_step_numba = None

# ----------------------------------------------------------------------------- GPU limits
# The GPU distance transform of CuPy / cuCIM (parallel banding algorithm) pads
# every block to a cube whose side is the longest side of the block, rounded up
# to a multiple of 32.  Up to a side of 1024 it packs the three coordinates
# into one 32-bit integer per voxel; above that it needs 64-bit integers, and
# its kernels address voxels with a 32-bit index, which overflows for sides
# above 1290 (1290^3 > 2^31) - an illegal memory access that leaves the CUDA
# session unusable.  A thin slab of a large scan is therefore the worst
# possible input.  BoneCanalNet only ever gives it near-cubic tiles with a
# side of at most ``GPU_EDT_MAX_SIDE`` (768 by default).
GPU_EDT_MAX_SIDE = 1024
GPU_BYTES_PER_VOXEL = 24            # peak GPU memory per voxel of a tile cube (distance transform or local thickness), with margin
GPU_TILE_SIDES = (1024, 896, 768, 640, 512, 448, 384, 320, 256, 192, 128, 96, 64, 32)
GPU_TILE_AUTO = (768, 256)          # range of tile sides used when ``gpu_tile`` is "auto"
GPU_MIN_CORE = 0.5                  # a tile must keep at least this share of its side as result (the rest is halo);
                                    # with less, the GPU would compute more than 8 times the voxels it returns

# One iteration of the local-thickness recursion (Dahl & Dahl 2023) as a single
# GPU kernel: only voxels whose value exceeds r are updated, from the maxima
# over their face-, edge- and corner-neighbours (identical to the CPU kernel).
_LT_KERNEL_BODY = """
float c = v;
if (c > r) {
    int x = (int)(i % nx);
    int y = (int)((i / nx) % ny);
    int z = (int)(i / ((ptrdiff_t)nx * ny));
    float m6 = c, m12 = c, m8 = c;
    for (int dz = -1; dz <= 1; dz++) {
        int zz = z + dz;
        if (zz < 0 || zz >= nz) continue;
        for (int dy = -1; dy <= 1; dy++) {
            int yy = y + dy;
            if (yy < 0 || yy >= ny) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int xx = x + dx;
                if (xx < 0 || xx >= nx) continue;
                int k = (dz != 0) + (dy != 0) + (dx != 0);
                if (k == 0) continue;
                float u = src[((ptrdiff_t)zz * ny + yy) * nx + xx];
                if (k == 1) { if (u > m6) m6 = u; }
                else if (k == 2) { if (u > m12) m12 = u; }
                else { if (u > m8) m8 = u; }
            }
        }
    }
    c = w0 * m6 + w1 * m12 + w2 * m8;
}
dst = c;
"""


def _make_lt_kernel(cp):
    return cp.ElementwiseKernel(
        "float32 v, raw float32 src, int32 nz, int32 ny, int32 nx, float32 r, float32 w0, float32 w1, float32 w2",
        "float32 dst", _LT_KERNEL_BODY, "bonecanalnet_lt_step")


def _is_oom(e) -> bool:
    text = (type(e).__name__ + " " + str(e)).lower()
    return any(k in text for k in ("outofmemory", "out of memory", "out_of_memory", "memoryallocation", "alloc_failed"))


def _is_busy(e) -> bool:
    text = str(e).lower()
    return "busy" in text or "unavailable" in text


def _splits(lo, hi, step):
    """[lo, hi) cut into pieces of at most ``step`` (one piece if step is None)."""
    if step is None or step >= hi - lo:
        return [(lo, hi)]
    return [(a, min(a + step, hi)) for a in range(lo, hi, step)]


class Backend:
    """Compute backend.

    device      "auto" (GPU if usable), "gpu" (error if not usable) or "cpu"
    gpu_id      which GPU to use (None: the first visible one)
    gpu_tile    "auto" or the largest tile side in voxels for GPU distance operations
    gpu_memory_fraction   share of the GPU memory free at that moment that one operation may use
    gpu_wait    seconds to wait for a busy GPU (memory or session) before that operation is done on the CPU
    """

    def __init__(self, device: str = "auto", threads: int = 0, gpu_id=None, gpu_tile="auto",
                 gpu_memory_fraction: float = 0.6, gpu_wait: float = 60.0):
        self._gpu_failures = 0
        self.gpu_disabled = None             # reason, if the GPU was switched off during the run
        self.threads = threads or os.cpu_count() or 1
        self.slab = 192                      # slab thickness of the slab-wise operations
        self.scratch = None                  # directory for memory-mapped scratch files (default: system temp)
        self.label_in_memory = 1.2e8         # label volumes with more voxels go to a scratch file
        self._scratch_files, self._stale = {}, []
        self.xp = np
        self.cp = None
        self.name = "cpu"
        self.gpu_name = None
        self.gpu_edt = None
        self.gpu_memory_fraction = float(min(max(gpu_memory_fraction, 0.05), 0.95))
        self.gpu_wait = float(gpu_wait or 0)
        self._gpu_busy_until = 0.0
        self._lt_kernel = None
        self._cedt_f32 = False
        self.stats = {"gpu_voxels": 0, "cpu_voxels": 0, "gpu_seconds": 0.0, "cpu_seconds": 0.0, "gpu_tiles": 0,
                      "gpu_oom_retries": 0, "gpu_busy_waits": 0, "gpu_peak_gb": 0.0, "tile_side": 0, "cpu_reasons": {}}
        if isinstance(gpu_tile, str) or gpu_tile is None:
            self._sides = [s for s in GPU_TILE_SIDES if GPU_TILE_AUTO[1] <= s <= GPU_TILE_AUTO[0]]
        else:
            t = int(min(max(int(gpu_tile), 16), GPU_EDT_MAX_SIDE))
            self._sides = [t] + [s for s in GPU_TILE_SIDES if s < t]
        if device in ("auto", "gpu"):
            try:
                self._init_gpu(gpu_id)
            except Exception as e:  # pragma: no cover - depends on hardware
                self.cp, self.name, self.gpu_name = None, "cpu", None
                if device == "gpu":
                    raise RuntimeError(f"GPU requested (device: gpu) but not usable: {type(e).__name__}: {e}")
                log.info("GPU not available (%s) - using the CPU with %d threads", type(e).__name__, self.threads)

    @classmethod
    def from_config(cls, cfg):
        sim = os.environ.get("BONECANALNET_SIMULATE_GPU")       # test hook: a simulated GPU (see gpusim.py), e.g. "1" or "free_gb=1.5"
        if sim and str(cfg.device).lower() != "cpu":
            from .gpusim import FakeCuPy, simulated_backend
            kw = dict(p.split("=") for p in sim.split(",") if "=" in p)
            fake = FakeCuPy(free_gb=float(kw.get("free_gb", 8.0)), fast=True)
            be = simulated_backend(fake, cfg.threads, gpu_tile=getattr(cfg, "gpu_tile", "auto"),
                                   gpu_memory_fraction=float(getattr(cfg, "gpu_memory_fraction", 0.6)), gpu_wait=0.0)
            be.gpu_name = f"cuda:{os.environ.get('BONECANALNET_GPU', 'simulated')}"
            return be
        return cls(cfg.device, cfg.threads, gpu_id=getattr(cfg, "gpu_id", None), gpu_tile=getattr(cfg, "gpu_tile", "auto"),
                   gpu_memory_fraction=float(getattr(cfg, "gpu_memory_fraction", 0.6)), gpu_wait=float(getattr(cfg, "gpu_wait", 60) or 0))

    # ------------------------------------------------------------------ GPU set-up
    def _init_gpu(self, gpu_id):  # pragma: no cover - needs CUDA
        label = os.environ.get("BONECANALNET_GPU")       # set by the scheduler together with CUDA_VISIBLE_DEVICES
        dev = 0
        if gpu_id is not None and label is None:
            label = str(gpu_id)
            if "cupy" not in sys.modules:                # make it the only visible GPU: valid for every thread and library
                os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            else:
                dev = int(gpu_id)
        import cupy as cp
        from cupyx.scipy import ndimage as cndi
        deadline = time.monotonic() + self.gpu_wait
        while True:                                      # a GPU in exclusive mode may be held by another program
            try:
                n = cp.cuda.runtime.getDeviceCount()
                if n < 1:
                    raise RuntimeError("no CUDA device")
                if dev >= n:
                    raise RuntimeError(f"gpu_id {gpu_id}: only {n} GPU(s) visible")
                cp.cuda.Device(dev).use()
                if int(cp.arange(4, dtype=cp.int32).sum()) != 6:
                    raise RuntimeError("GPU arithmetic check failed")
                break
            except Exception as e:
                if not _is_busy(e) or time.monotonic() > deadline:
                    raise
                log.info("GPU busy (%s) - waiting", str(e)[:80])
                time.sleep(5)
        self.cp, self._cndi = cp, cndi
        try:  # cuCIM's EDT is the reference implementation (the same algorithm)
            from cucim.core.operations.morphology import distance_transform_edt as cedt
            self.gpu_edt = "cucim"
        except Exception:
            cedt = cndi.distance_transform_edt
            self.gpu_edt = "cupyx"
        self._cedt = cedt
        try:
            import inspect
            self._cedt_f32 = "float64_distances" in inspect.signature(cedt).parameters
        except Exception:
            self._cedt_f32 = False
        self.name = "gpu"
        self.gpu_name = f"cuda:{label if label is not None else cp.cuda.Device().id}"
        self._self_test()
        mem = self.gpu_memory()
        if mem:
            log.info("GPU %s: %.1f of %.1f GB free | distance transform: %s | local thickness: %s | tiles up to %d voxels",
                     self.gpu_name, mem[0] / 2**30, mem[1] / 2**30, self.gpu_edt,
                     "compiled kernel" if self._lt_kernel is not None else "array formulation", self._sides[0])

    def _self_test(self):
        """Tiny comparison of the GPU primitives with the CPU ones (a fraction of
        a second).  A wrong distance transform makes the GPU unusable; a
        problem with the compiled local-thickness kernel only selects the
        slower array formulation."""
        cp = self.cp
        rng = np.random.default_rng(0)
        m = rng.random((40, 28, 36)) > 0.004            # scattered background voxels: distances up to about 8 voxels
        ref = _edt.edt(m, black_border=False)
        got = cp.asnumpy(self._gedt(cp.asarray(m)))
        if got.shape != ref.shape or not np.allclose(got, ref, atol=1e-3):
            raise RuntimeError("the GPU distance transform does not reproduce the CPU result")
        d = np.minimum(ref, 5).astype(np.float32) * (rng.random(ref.shape) > 0.2)   # a phase with holes
        try:
            self._lt_kernel = _make_lt_kernel(cp)
            a = cp.asnumpy(self._lt_gpu(cp.asarray(d), 5))
            b = cp.asnumpy(_lt_core(cp, cp.asarray(d), 5))
            if not np.allclose(a, b, atol=1e-4):
                raise RuntimeError("result differs from the array formulation")
        except Exception as e:
            self._lt_kernel = None
            log.info("compiled GPU kernel for local thickness not used (%s: %s) - array formulation instead",
                     type(e).__name__, str(e)[:80])
        self._free_gpu()

    # ------------------------------------------------------------------ GPU helpers
    def gpu_memory(self):
        """(free, total) bytes on the GPU right now, or None.  ``free`` includes
        the blocks this process holds in its own pool without using them."""
        if self.cp is None:
            return None
        try:
            free, total = self.cp.cuda.Device().mem_info
            try:
                free += self.cp.get_default_memory_pool().free_bytes()
            except Exception:
                pass
            return int(free), int(total)
        except Exception as e:                      # the session does not answer any more
            if not self._gpu_alive():
                self._gpu_lost(e)
            return None

    def _free_gpu(self):
        """Give GPU memory and page-locked host buffers back."""
        if self.cp is None:
            return
        try:
            used = self.cp.get_default_memory_pool().total_bytes() / 2**30
            self.stats["gpu_peak_gb"] = round(max(self.stats["gpu_peak_gb"], used), 2)
        except Exception:
            pass
        for pool in ("get_default_memory_pool", "get_default_pinned_memory_pool"):
            try:
                getattr(self.cp, pool)().free_all_blocks()
            except Exception:
                pass

    def close(self):
        """Release everything this backend holds on the GPU."""
        self._free_gpu()

    def _gpu_alive(self) -> bool:
        try:
            return int(self.cp.arange(4, dtype=self.cp.int32).sum()) == 6
        except Exception:
            return False

    def _why_cpu(self, reason):
        r = self.stats["cpu_reasons"]
        r[reason] = r.get(reason, 0) + 1

    def _gpu_error(self, e) -> str:
        """Classify a GPU error: "oom" (try smaller tiles) or "failed" (this
        operation goes to the CPU).  If the CUDA session no longer answers,
        the GPU is switched off for the rest of this process."""
        name, msg = type(e).__name__, str(e)
        self._free_gpu()
        if self.cp is None:                          # already switched off
            return "failed"
        if _is_oom(e):
            return "oom"
        self._gpu_failures += 1
        if self._gpu_alive() and self._gpu_failures < 5:
            log.warning("GPU operation failed (%s: %s) - repeated on the CPU; the GPU stays in use", name, msg[:100])
            self._why_cpu("GPU operation failed")
            return "failed"
        self._gpu_lost(e)
        return "failed"

    def _gpu_lost(self, e):
        name, msg = type(e).__name__, str(e)
        log.warning("The GPU session stopped responding (%s: %s). The rest of this scan runs on the CPU with %d threads; "
                    "the results are not affected, and the next scan starts with a new GPU session.",
                    name, msg[:100], self.threads)
        self.gpu_disabled = f"{name}: {msg[:100]}"
        self.cp = None
        self.name = "cpu"

    def _fits(self, n_bytes) -> bool:
        mem = self.gpu_memory()
        return mem is not None and n_bytes <= self.gpu_memory_fraction * mem[0]

    def _tile_side(self, h: int, below=None) -> int:
        """Side (voxels) of the cubic GPU tiles for an operation with halo
        ``h``: the largest that fits into the GPU memory free right now.
        0: do this operation on the CPU."""
        if self.cp is None:
            return 0
        sides = [s for s in self._sides if below is None or s < below]
        sides = [s for s in sides if s - 2 * h >= max(int(s * GPU_MIN_CORE), 8)]
        if not sides:
            self._why_cpu("out of GPU memory" if below is not None else "radius too large for GPU tiles")
            return 0
        if time.monotonic() < self._gpu_busy_until:
            self._why_cpu("GPU memory occupied")
            return 0
        t_end = time.monotonic() + (self.gpu_wait if below is None else 0)
        waited = False
        while True:
            mem = self.gpu_memory()
            if mem is None:
                self._why_cpu("GPU memory unknown")
                return 0
            for s in sides:
                if GPU_BYTES_PER_VOXEL * s ** 3 <= self.gpu_memory_fraction * mem[0]:
                    return s
            if time.monotonic() >= t_end:
                break
            if not waited:
                waited = True
                self.stats["gpu_busy_waits"] += 1
                log.info("GPU memory occupied by other programs (%.1f of %.1f GB free) - waiting up to %d s",
                         mem[0] / 2**30, mem[1] / 2**30, self.gpu_wait)
            time.sleep(2)
        if below is None:
            self._gpu_busy_until = time.monotonic() + 120
            log.warning("Not enough free GPU memory (%.1f of %.1f GB free; other programs use the rest): the next steps run on "
                        "the CPU and the GPU is tried again in 2 minutes", mem[0] / 2**30, mem[1] / 2**30)
            self._why_cpu("GPU memory occupied")
        else:
            self._why_cpu("out of GPU memory")
        return 0

    def _chunk(self, h: int) -> int:
        """Slab thickness for an operation with halo ``h``: the configured
        slab on the CPU, the core of a GPU tile on the GPU."""
        if self.cp is not None and time.monotonic() >= self._gpu_busy_until:
            s = [s for s in self._sides if s - 2 * h >= max(int(s * GPU_MIN_CORE), 8)]
            if s:
                mem = self.gpu_memory()
                for side in s:
                    if mem and GPU_BYTES_PER_VOXEL * side ** 3 <= self.gpu_memory_fraction * mem[0]:
                        return side - 2 * h
        return self.slab

    def _on_gpu(self, h, fn_gpu, fn_cpu, n_voxels):
        """Run ``fn_gpu(tile_side)``; smaller tiles after an out-of-memory
        error; ``fn_cpu()`` if the GPU cannot do it."""
        side = self._tile_side(h)
        while side:
            t0 = time.perf_counter()
            try:
                out = fn_gpu(side)
                self._free_gpu()
                self.stats["gpu_voxels"] += int(n_voxels)
                self.stats["gpu_seconds"] += time.perf_counter() - t0
                self.stats["tile_side"] = max(self.stats["tile_side"], side)
                return out
            except Exception as e:
                if self._gpu_error(e) != "oom":
                    break
                self.stats["gpu_oom_retries"] += 1
                smaller = self._tile_side(h, below=side)
                log.info("GPU out of memory with tiles of %d voxels - %s", side,
                         f"retrying with {smaller}" if smaller else "this operation is done on the CPU")
                side = smaller
        t0 = time.perf_counter()
        out = fn_cpu()
        self.stats["cpu_voxels"] += int(n_voxels)
        self.stats["cpu_seconds"] += time.perf_counter() - t0
        return out

    def _gedt(self, g):
        """Distance transform of a GPU boolean array (float32)."""
        if self._cedt_f32:
            return self._cedt(g, float64_distances=False)
        return self._cedt(g).astype(self.cp.float32, copy=False)

    def _lt_gpu(self, d, n_iter):
        """Local thickness of a GPU distance map (float32, C order)."""
        cp = self.cp
        if self._lt_kernel is None:
            return _lt_core(cp, d, n_iter)
        n = min(int(n_iter), int(np.ceil(float(d.max()))))       # later iterations change nothing
        nz, ny, nx = d.shape
        a, b = cp.ascontiguousarray(d), cp.empty_like(d)
        w = [np.float32(v) for v in _W]
        for r in range(n):
            self._lt_kernel(a, a, np.int32(nz), np.int32(ny), np.int32(nx), np.float32(r), w[0], w[1], w[2], b)
            a, b = b, a
        return a

    def _lt_cpu(self, dist, n_iter):
        if _lt_core_numba is not None:
            try:
                _nb.set_num_threads(min(self.threads, _nb.config.NUMBA_NUM_THREADS))
            except Exception:
                pass
            return _lt_core_numba(np.ascontiguousarray(dist, dtype=np.float32).copy(), int(n_iter),
                                  np.float32(_W[0]), np.float32(_W[1]), np.float32(_W[2]))
        return _lt_core(np, dist.copy(), n_iter)

    # ---------------------------------------------------------------------- EDT
    def _edt_cpu(self, mask):
        return _edt.edt(np.ascontiguousarray(mask), black_border=False, parallel=self.threads)

    def edt(self, mask: np.ndarray) -> np.ndarray:
        """Distance (voxels, float32) of every True voxel to the nearest False voxel.
        Voxels outside the array are *not* treated as background.

        The whole array is one block (distances are not limited), so this is
        meant for moderately sized arrays; on the GPU it is used when the cube
        the array is padded to has a side <= ``GPU_EDT_MAX_SIDE`` and fits
        into the free GPU memory."""
        mask = np.ascontiguousarray(mask)
        if self.cp is not None and mask.ndim == 3 and mask.size:
            side = -(-max(mask.shape) // 32) * 32
            if side > GPU_EDT_MAX_SIDE:
                self._why_cpu("undivided block longer than 1024 voxels")
            elif not self._fits(GPU_BYTES_PER_VOXEL * side ** 3):
                self._why_cpu("undivided block larger than the free GPU memory")
            elif not mask.all():
                t0 = time.perf_counter()
                try:
                    cp = self.cp
                    res = cp.asnumpy(self._gedt(cp.asarray(mask)))
                    self._free_gpu()
                    self.stats["gpu_voxels"] += mask.size
                    self.stats["gpu_seconds"] += time.perf_counter() - t0
                    return res
                except Exception as e:
                    self._gpu_error(e)
        t0 = time.perf_counter()
        res = self._edt_cpu(mask)
        self.stats["cpu_voxels"] += mask.size
        self.stats["cpu_seconds"] += time.perf_counter() - t0
        return res

    # ------------------------------------------- distance of a box, limited to a reach
    def _region(self, mask, zs, ys, xs, h, cap=None, cmp=None, invert=False):
        """Distances inside the box ``zs`` x ``ys`` x ``xs`` (pairs start, stop)
        of ``mask``, evaluated from the box plus a halo of ``h`` voxels - exact
        for all distances < h.

        cap          -> float32 array  min(EDT, cap)
        cmp=(op, r)  -> boolean array  EDT <= r ("le")  or  EDT > r ("gt")
        invert       -> the EDT of ``~mask``

        On the GPU the box is processed in cubic tiles sized from the free GPU
        memory; on the CPU as one block (the callers pass slabs)."""
        shape = (zs[1] - zs[0], ys[1] - ys[0], xs[1] - xs[0])
        n = shape[0] * shape[1] * shape[2]
        return self._on_gpu(h, lambda side: self._region_tiles(mask, zs, ys, xs, h, cap, cmp, invert, side),
                            lambda: self._region_tiles(mask, zs, ys, xs, h, cap, cmp, invert, 0), n)

    def _region_tiles(self, mask, zs, ys, xs, h, cap, cmp, invert, side):
        gpu = side > 0
        cp = self.cp if gpu else None
        step = side - 2 * h if gpu else None
        nz, ny, nx = mask.shape
        out = np.empty((zs[1] - zs[0], ys[1] - ys[0], xs[1] - xs[0]), bool if cmp else np.float32)

        def const(inf):
            if cmp:
                return (cmp[0] == "gt") if inf else (cmp[0] == "le")
            return np.float32(cap) if inf else np.float32(0)

        for z0, z1 in _splits(zs[0], zs[1], step):
            for y0, y1 in _splits(ys[0], ys[1], step):
                for x0, x1 in _splits(xs[0], xs[1], step):
                    a, b = max(z0 - h, 0), min(z1 + h, nz)
                    ya, yb = max(y0 - h, 0), min(y1 + h, ny)
                    xa, xb = max(x0 - h, 0), min(x1 + h, nx)
                    blk = mask[a:b, ya:yb, xa:xb]
                    blk = ~blk if invert else np.ascontiguousarray(blk)
                    dst = (slice(z0 - zs[0], z1 - zs[0]), slice(y0 - ys[0], y1 - ys[0]), slice(x0 - xs[0], x1 - xs[0]))
                    if not blk.any():                    # no foreground: distance 0 everywhere
                        out[dst] = const(False)
                        continue
                    if blk.all():                        # no background within reach
                        out[dst] = const(True)
                        continue
                    core = (slice(z0 - a, z1 - a), slice(y0 - ya, y1 - ya), slice(x0 - xa, x1 - xa))
                    if gpu:
                        d = self._gedt(cp.asarray(blk))[core]
                        if cmp:
                            res = (d <= cp.float32(cmp[1])) if cmp[0] == "le" else (d > cp.float32(cmp[1]))
                        else:
                            res = cp.minimum(d, cp.float32(cap))
                        out[dst] = cp.asnumpy(res)
                        del d, res
                        self.stats["gpu_tiles"] += 1
                    else:
                        d = self._edt_cpu(blk)[core]
                        if cmp:
                            out[dst] = (d <= np.float32(cmp[1])) if cmp[0] == "le" else (d > np.float32(cmp[1]))
                        else:
                            out[dst] = np.minimum(d, np.float32(cap))
                        del d
        return out

    # -------------------------------------------- morphology by thresholded EDT
    def _edt_threshold(self, mask, r, invert, op, chunk=None):
        """``EDT(mask or ~mask) <= r`` or ``> r`` for the whole array.

        The EDT of a block plus a halo of ceil(r)+1 voxels is exact for all
        distances <= r, which is all a threshold at r needs.  Only one
        block-sized float array exists at any time, so morphology on a
        10^9-voxel array costs a few hundred MB instead of 4 bytes per voxel."""
        nz, ny, nx = mask.shape
        h = int(np.ceil(r)) + 1
        chunk = chunk or self._chunk(h)
        out = np.empty(mask.shape, bool)
        for z0 in range(0, nz, chunk):
            z1 = min(z0 + chunk, nz)
            out[z0:z1] = self._region(mask, (z0, z1), (0, ny), (0, nx), h, cmp=(op, r), invert=invert)
        return out

    def dilate(self, mask, r):
        return self._edt_threshold(mask, r, True, "le")

    def erode(self, mask, r):
        return self._edt_threshold(mask, r, False, "gt")

    def closing(self, mask, r):
        return self.erode(self.dilate(mask, r), r)

    def opening(self, mask, r):
        """Opening by a ball of radius r."""
        core = self.erode(mask, r)
        if not core.any():
            return core
        out = self.dilate(core, r)
        out &= mask
        return out

    def capped_edt(self, mask, cap, chunk=None, out_dtype=np.float32):
        """min(EDT(mask), cap), computed block-wise (exact, see _edt_threshold)."""
        nz, ny, nx = mask.shape
        h = int(np.ceil(cap)) + 1
        chunk = chunk or self._chunk(h)
        out = np.zeros(mask.shape, out_dtype)
        for z0 in range(0, nz, chunk):
            z1 = min(z0 + chunk, nz)
            if not mask[max(z0 - h, 0):min(z1 + h, nz)].any():
                continue
            out[z0:z1] = self._region(mask, (z0, z1), (0, ny), (0, nx), h, cap=cap)
        return out

    def capped_edt_sparse(self, mask, at, cap, chunk=None):
        """min(EDT(mask), cap) evaluated only at the voxels of ``at`` (1D, C order)."""
        nz, ny, nx = mask.shape
        h = int(np.ceil(cap)) + 1
        chunk = chunk or self._chunk(h)
        parts = []
        for z0 in range(0, nz, chunk):
            z1 = min(z0 + chunk, nz)
            sel = at[z0:z1]
            occ = np.nonzero(sel.any(axis=0))
            if not occ[0].size:
                continue
            ys, xs = (int(occ[0].min()), int(occ[0].max()) + 1), (int(occ[1].min()), int(occ[1].max()) + 1)
            d = self._region(mask, (z0, z1), ys, xs, h, cap=cap)
            parts.append(d[sel[:, ys[0]:ys[1], xs[0]:xs[1]]])
            del d
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    # ------------------------------------------------------------ local thickness
    def local_thickness(self, dist: np.ndarray, chunk: int = 256, stride: int = 1) -> np.ndarray:
        """Local thickness expressed as a *radius* (voxels) from an EDT map.

        ``stride`` > 1 evaluates the transform on a regularly sub-sampled
        lattice (the "scaled" algorithm of Dahl & Dahl) - used for large-scale
        phases such as the marrow cavity or the cortex.  The result then has
        the sub-sampled shape and is expressed in full-resolution voxels.
        """
        if stride > 1:
            d = np.ascontiguousarray(dist[::stride, ::stride, ::stride]) / np.float32(stride)
            return self.local_thickness(d, chunk=chunk) * np.float32(stride)
        dist = np.asarray(dist, dtype=np.float32)
        rmax = float(dist.max()) if dist.size else 0.0
        halo = int(np.ceil(rmax)) + 2
        nz = dist.shape[0]
        if nz <= chunk + 2 * halo or halo > chunk:
            return self._lt_block(dist, int(rmax))
        out = np.zeros_like(dist)
        for z0 in range(0, nz, chunk):
            z1 = min(z0 + chunk, nz)
            a, b = max(z0 - halo, 0), min(z1 + halo, nz)
            block = dist[a:b]
            if not block[z0 - a:z1 - a].any():
                continue
            # crop the slab in-plane to its occupied bounding box (+halo)
            occ = np.nonzero(block.any(axis=0))
            y0, y1 = max(occ[0].min() - halo, 0), min(occ[0].max() + halo + 1, dist.shape[1])
            x0, x1 = max(occ[1].min() - halo, 0), min(occ[1].max() + halo + 1, dist.shape[2])
            res = self._lt_block(np.ascontiguousarray(block[:, y0:y1, x0:x1]), int(rmax))
            out[z0:z1, y0:y1, x0:x1] = res[z0 - a:z1 - a]
        return out

    def _lt_block(self, dist, n_iter):
        """Local thickness of one block (host array in, host array out)."""
        per_voxel = 16 if self._lt_kernel is not None else 28
        if self.cp is not None and dist.size and not self._fits(per_voxel * dist.size):
            self._why_cpu("undivided block larger than the free GPU memory")
        elif self.cp is not None and dist.size:
            t0 = time.perf_counter()
            try:
                cp = self.cp
                res = cp.asnumpy(self._lt_gpu(cp.asarray(dist, dtype=cp.float32), n_iter))
                self._free_gpu()
                self.stats["gpu_voxels"] += dist.size
                self.stats["gpu_seconds"] += time.perf_counter() - t0
                return res
            except Exception as e:
                self._gpu_error(e)
        t0 = time.perf_counter()
        res = self._lt_cpu(dist, n_iter)
        self.stats["cpu_voxels"] += dist.size
        self.stats["cpu_seconds"] += time.perf_counter() - t0
        return res

    def _lt_fine(self, phase, free, cap, n_iter, h, side):
        """Local thickness up to ``cap`` at the voxels of ``phase`` (1D, C
        order).  side > 0: cubic GPU tiles of that side; 0: CPU slabs."""
        gpu = side > 0
        cp = self.cp if gpu else None
        nz, ny, nx = phase.shape
        cz = side - 2 * h if gpu else self.slab
        cyx = side - 2 * h if gpu else None
        capf = np.float32(cap)
        parts = []
        for z0 in range(0, nz, cz):
            z1 = min(z0 + cz, nz)
            core = phase[z0:z1]
            occ = np.nonzero(core.any(axis=0))
            if not occ[0].size:
                continue
            Y0, Y1, X0, X1 = int(occ[0].min()), int(occ[0].max()) + 1, int(occ[1].min()), int(occ[1].max()) + 1
            buf = np.zeros((z1 - z0, Y1 - Y0, X1 - X0), np.float32)
            a, b = max(z0 - h, 0), min(z1 + h, nz)
            for y0, y1 in _splits(Y0, Y1, cyx):
                for x0, x1 in _splits(X0, X1, cyx):
                    if cyx is not None and not core[:, y0:y1, x0:x1].any():
                        continue
                    ya, yb = max(y0 - h, 0), min(y1 + h, ny)
                    xa, xb = max(x0 - h, 0), min(x1 + h, nx)
                    fb = np.ascontiguousarray(free[a:b, ya:yb, xa:xb])
                    pb = np.ascontiguousarray(phase[a:b, ya:yb, xa:xb])
                    sl = (slice(z0 - a, z1 - a), slice(y0 - ya, y1 - ya), slice(x0 - xa, x1 - xa))
                    dst = (slice(None), slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0))
                    if not fb.any():
                        continue
                    whole = fb.all()                     # no background within reach: the capped distance is the cap
                    if gpu:
                        d = cp.full(fb.shape, capf, cp.float32) if whole else self._gedt(cp.asarray(fb))
                        cp.minimum(d, capf, out=d)
                        d *= cp.asarray(pb)
                        lt = self._lt_gpu(d, n_iter)
                        buf[dst] = cp.asnumpy(lt[sl])
                        del d, lt
                        self.stats["gpu_tiles"] += 1
                    else:
                        d = np.full(fb.shape, capf, np.float32) if whole else self._edt_cpu(fb)
                        np.minimum(d, capf, out=d)
                        d *= pb
                        buf[dst] = self._lt_cpu(d, n_iter)[sl]
                        del d
            parts.append(buf[core[:, Y0:Y1, X0:X1]])
            del buf
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def local_thickness_sparse(self, phase, free=None, cap=16.0, chunk=None, coarse_target=2.5e7):
        """Local thickness (as a radius, voxels) of ``phase``, returned only at
        its voxels (1D float32 array in C order), without ever holding a
        full-size float volume.

        ``free``: the space inscribed spheres may occupy (default: ``phase``).
        For a pore space this is "everything that is not bone", so that pore
        radii do not shrink artificially at the mouths.

        Two scales are combined:
          * radii up to ``cap`` are computed at full resolution, block by
            block, from the EDT capped at ``cap`` (exact: a voxel covered by a
            larger sphere is also covered by a sphere of radius ``cap``).  A
            block carries a halo of 2 cap + 2 voxels - cap for the spheres
            that reach into it and cap + 1 for the distances of their centres
            - so the result does not depend on how the volume is cut into
            blocks (CPU slabs or GPU tiles);
          * where the result reaches ``cap`` the radius is taken from a
            down-sampled copy (scaled algorithm of Dahl & Dahl), accurate to
            about one coarse voxel.
        The number of full-resolution iterations is ``cap`` instead of the
        radius of the largest cavity."""
        free = phase if free is None else free
        nz, ny, nx = phase.shape
        n_iter = int(cap)
        h = 2 * int(np.ceil(cap)) + 2
        vals = self._on_gpu(h, lambda side: self._lt_fine(phase, free, cap, n_iter, h, side),
                            lambda: self._lt_fine(phase, free, cap, n_iter, h, 0), phase.size)
        if not vals.size:
            return vals
        sat = vals >= cap - 0.75
        if sat.any():                    # larger structures: coarse scale
            s = int(max(2, np.ceil((phase.size / coarse_target) ** (1 / 3))))
            # (1) rough upper bound of the largest radius from a pooled copy
            zc, yc, xc = nz // s, ny // s, nx // s
            est = float(cap)
            if min(zc, yc, xc) >= 2:
                fc = np.empty((zc, yc, xc), bool)
                step = max(64 // s, 1)
                for i in range(0, zc, step):
                    j = min(i + step, zc)
                    fc[i:j] = phase[i * s:j * s, :yc * s, :xc * s].reshape(j - i, s, yc, s, xc, s).all(axis=(1, 3, 5))
                if fc.any():
                    est = max(est, float(self.edt(fc).max()) * s)
                del fc
            H = int(np.ceil(est)) + 3 * s + 2
            # (2) exact EDT, kept only on a lattice of stride s
            lz, ly, lx = -(-nz // s), -(-ny // s), -(-nx // s)
            dc = np.zeros((lz, ly, lx), np.float32)
            cz = max(((chunk or self._chunk(H)) // s) * s, s)
            for z0 in range(0, nz, cz):
                z1 = min(z0 + cz, nz)
                occ = np.nonzero(phase[z0:z1].any(axis=0))
                if not occ[0].size:
                    continue
                y0, y1 = (int(occ[0].min()) // s) * s, int(occ[0].max()) + 1
                x0, x1 = (int(occ[1].min()) // s) * s, int(occ[1].max()) + 1
                d = self._region(free, (z0, z1), (y0, y1), (x0, x1), H, cap=H)
                sub = d[::s, ::s, ::s] * phase[z0:z1:s, y0:y1:s, x0:x1:s]
                dc[z0 // s:z0 // s + sub.shape[0], y0 // s:y0 // s + sub.shape[1], x0 // s:x0 // s + sub.shape[2]] = sub
                del d, sub
            dc /= np.float32(s)
            ltc = self._lt_block(dc, int(float(dc.max()))) if dc.any() else dc
            del dc
            ltc = np.maximum(ltc, _shift_max(np, ltc, _OFF[1] + _OFF[2] + _OFF[3]))   # flow over the rim
            ltc *= np.float32(s)
            pos = np.flatnonzero(phase)[sat]
            z, rem = np.divmod(pos, ny * nx)
            y, x = np.divmod(rem, nx)
            del pos, rem
            r_ = lambda v, n: np.minimum((v + s // 2) // s, n - 1)
            big = ltc[r_(z, lz), r_(y, ly), r_(x, lx)]
            vals[sat] = np.maximum(big, np.float32(cap))
        return vals

    # ------------------------------------------------------- connected components
    def label(self, mask, connectivity=26):
        """Connected-component labels (``cc3d``).  For large arrays the 32-bit
        label volume (4 bytes per voxel) is written to a memory-mapped scratch
        file instead of RAM; call :meth:`release` when done."""
        import cc3d
        if mask.size < self.label_in_memory:
            return cc3d.connected_components(mask, connectivity=connectivity, return_N=True)
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".labels", dir=self.scratch)
        os.close(fd)
        lab, n = cc3d.connected_components(mask, connectivity=connectivity, return_N=True, out_file=path)
        self._scratch_files[id(lab)] = path
        return lab, n

    def release(self, lab):
        """Delete the scratch file behind a label volume returned by :meth:`label`."""
        path = self._scratch_files.pop(id(lab), None)
        if path is not None:
            try:
                mm = getattr(lab, "_mmap", None)
                if mm is not None:
                    mm.close()
            except Exception:
                pass
            try:
                os.remove(path)
            except OSError:          # Windows keeps mapped files locked until collected
                self._stale.append(path)

    def cleanup(self):
        import gc
        gc.collect()
        for path in list(self._stale) + list(self._scratch_files.values()):
            try:
                os.remove(path)
            except OSError:
                pass
        self._stale, self._scratch_files = [], {}

    def describe(self) -> dict:
        g, c = self.stats["gpu_voxels"], self.stats["cpu_voxels"]
        d = {"backend": self.name, "threads": self.threads, "gpu": self.gpu_name if self.cp is not None else None,
             "gpu_disabled": self.gpu_disabled}
        if self.gpu_name is not None or self.gpu_disabled:
            d.update({"gpu_edt": self.gpu_edt, "gpu_local_thickness": "compiled kernel" if self._lt_kernel is not None else "array formulation",
                      "gpu_share": round(g / (g + c), 3) if g + c else None,
                      "gpu_tile_side": self.stats["tile_side"], "gpu_tiles": self.stats["gpu_tiles"],
                      "gpu_peak_gb": self.stats["gpu_peak_gb"], "gpu_oom_retries": self.stats["gpu_oom_retries"],
                      "gpu_busy_waits": self.stats["gpu_busy_waits"],
                      "gpu_seconds": round(self.stats["gpu_seconds"], 1), "cpu_seconds_distance": round(self.stats["cpu_seconds"], 1),
                      "cpu_reasons": dict(self.stats["cpu_reasons"])})
        return d
