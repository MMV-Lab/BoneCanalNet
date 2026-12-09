"""A stand-in for a CUDA GPU, for testing the GPU code path without one.

``FakeCuPy`` behaves like the part of CuPy that the backend uses, computes
with NumPy / SciPy on the CPU, and imitates the three things that go wrong on
real hardware:

* **limited memory** - every distance transform "allocates" memory for the
  cube it is padded to and raises an out-of-memory error if that exceeds the
  free memory (which a test can change at any time, like another program
  starting on the same card);
* **the size limit of the GPU distance transform** - a block whose padded cube
  has a side above 1290 voxels raises an illegal-address error and leaves the
  session unusable, exactly like CuPy/cuCIM do;
* **a lost session** - after such an error every later call fails.

It is used by the test-suite and by ``bonecanalnet gpu-check --simulate``.
It says nothing about speed, and it cannot show that a real GPU, driver and
CuPy installation work: ``bonecanalnet gpu-check`` on the real machine does.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


class FakeOutOfMemoryError(MemoryError):
    pass


class FakeCUDAError(RuntimeError):
    pass


class _Pool:
    def __init__(self, owner):
        self.owner = owner

    def free_all_blocks(self):
        self.owner.released += 1

    def free_bytes(self):
        return 0

    def total_bytes(self):
        return self.owner.peak


class _Device:
    def __init__(self, owner):
        self.owner, self.id = owner, 0

    @property
    def mem_info(self):
        self.owner._check()
        return int(self.owner.free), int(self.owner.total)

    def use(self):
        return None


class _Cuda:
    def __init__(self, owner):
        self.owner = owner

    def Device(self, *a):
        return _Device(self.owner)


class FakeCuPy:
    """NumPy with the CuPy functions the backend calls."""

    def __init__(self, free_gb=8.0, total_gb=None, edt_bytes_per_voxel=14, max_side=1290, fast=False):
        self.fast = fast                     # distance transform of the `edt` package instead of SciPy (large test volumes)
        self.free = free_gb * 2**30
        self.total = (total_gb or free_gb) * 2**30
        self.edt_bytes_per_voxel = edt_bytes_per_voxel
        self.max_side = max_side
        self.dead = False
        self.released = 0
        self.peak = 0
        self.edt_calls = []                  # padded cube side of every distance transform
        self.cuda = _Cuda(self)
        self.fail_next = None                # an exception to raise at the next distance transform (once)

    # ---- behaviour of the device
    def _check(self):
        if self.dead:
            raise FakeCUDAError("cudaErrorIllegalAddress: an illegal memory access was encountered")

    def edt(self, g, float64_distances=False):
        """Imitation of cupyx.scipy.ndimage.distance_transform_edt."""
        self._check()
        if self.fail_next is not None:
            e, self.fail_next = self.fail_next, None
            raise e
        side = -(-max(g.shape) // 32) * 32
        need = self.edt_bytes_per_voxel * side ** 3 * (2 if side > 1024 else 1)
        if side > self.max_side:
            self.dead = True
            raise FakeCUDAError("CUDA_ERROR_ILLEGAL_ADDRESS: an illegal memory access was encountered")
        if need > self.free:
            raise FakeOutOfMemoryError(f"Out of memory allocating {need:,} bytes")
        self.peak = max(self.peak, need)
        self.edt_calls.append(side)
        if self.fast:
            import edt as _edt
            return _edt.edt(np.ascontiguousarray(g), black_border=False)
        d = ndi.distance_transform_edt(g)
        return d if float64_distances else d.astype(np.float32)

    # ---- the CuPy functions used by the backend
    def asarray(self, a, dtype=None):
        self._check()
        return np.array(a, dtype=dtype, copy=True)       # a copy, like a transfer to the device

    def asnumpy(self, a):
        self._check()
        return np.array(a, copy=True)

    def arange(self, *a, **k):
        self._check()
        return np.arange(*a, **k)

    def get_default_memory_pool(self):
        return _Pool(self)

    def get_default_pinned_memory_pool(self):
        return _Pool(self)

    def ElementwiseKernel(self, *a, **k):
        raise NotImplementedError("no compiler in the simulated GPU")

    def lt_kernel(self):
        """Stand-in for the compiled local-thickness kernel (same call signature)."""
        from .backend import _lt_step_numba

        def step(v, src, nz, ny, nx, r, w0, w1, w2, dst):
            self._check()
            _lt_step_numba(src, dst, r, w0, w1, w2)
        return step

    def __getattr__(self, name):
        return getattr(np, name)


def simulated_backend(fake=None, threads=0, gpu_tile=64, gpu_memory_fraction=0.6, gpu_wait=0.0, kernel=True):
    """A :class:`~bonecanalnet.backend.Backend` whose GPU is a :class:`FakeCuPy`.
    ``kernel``: use the stand-in of the compiled local-thickness kernel
    (False: the array formulation)."""
    from .backend import Backend
    fake = fake or FakeCuPy()
    be = Backend("cpu", threads, gpu_tile=gpu_tile, gpu_memory_fraction=gpu_memory_fraction, gpu_wait=gpu_wait)
    be.cp, be._cndi, be._cedt, be._cedt_f32 = fake, None, fake.edt, True
    be.name, be.gpu_name, be.gpu_edt = "gpu", "cuda:simulated", "simulated"
    if kernel:
        try:
            be._lt_kernel = fake.lt_kernel()
        except Exception:
            be._lt_kernel = None
    return be
