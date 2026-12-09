"""The GPU code path, exercised without a GPU (see bonecanalnet/gpusim.py):
tiling, memory handling, error handling, process isolation and the
assignment of several GPUs.  Real hardware is checked with
`bonecanalnet gpu-check`."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

from bonecanalnet import gpu as G, parallel as PA, study as ST
from bonecanalnet.backend import Backend, GPU_BYTES_PER_VOXEL
from bonecanalnet.config import Config
from bonecanalnet.gpusim import FakeCuPy, FakeCUDAError, FakeOutOfMemoryError, simulated_backend
from bonecanalnet.phantom import KneeParams, make_knee_ct


def structure(shape, sigma=3.0, seed=0):
    rng = np.random.default_rng(seed)
    return ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma) > 0


@pytest.mark.parametrize("shape,kernel", [((70, 150, 90), True), ((40, 200, 33), False)])
def test_gpu_tiles_reproduce_the_cpu_results(shape, kernel):
    m, free, at = structure(shape, seed=1), structure(shape, 2, 3), structure(shape, 2, 7)
    cpu = Backend("cpu"); cpu.slab = 48
    fake = FakeCuPy(free_gb=1.0)
    gpu = simulated_backend(fake, gpu_tile=64, kernel=kernel)
    for r in (1.0, 2.5, 6.0):
        for op in ("dilate", "erode", "closing", "opening"):
            assert (getattr(cpu, op)(m, r) == getattr(gpu, op)(m, r)).all(), (op, r)
    a, b = cpu.capped_edt(m, 8.0), gpu.capped_edt(m, 8.0)
    assert np.abs(a - b).max() < 1e-4
    assert np.abs(a - np.minimum(ndi.distance_transform_edt(m), 8.0)).max() < 1e-4
    a, b = cpu.capped_edt_sparse(m, at & m, 8.0), gpu.capped_edt_sparse(m, at & m, 8.0)
    assert a.shape == b.shape and np.abs(a - b).max() < 1e-4
    a, b = cpu.local_thickness_sparse(m, free=m | free, cap=5.0), gpu.local_thickness_sparse(m, free=m | free, cap=5.0)
    assert a.shape == b.shape == (int(m.sum()),) and np.abs(a - b).max() < 1e-4
    d = gpu.describe()
    assert d["gpu_share"] > 0.9 and gpu.gpu_disabled is None and d["gpu_tiles"] > 20
    assert fake.released > 0                                   # GPU memory is given back after the operations


def test_local_thickness_does_not_depend_on_the_blocks():
    """The halo makes the block-wise result equal to the undivided one."""
    m = structure((90, 70, 60), 4, seed=4)
    a = Backend("cpu"); a.slab = 16
    b = Backend("cpu"); b.slab = 4096
    assert np.array_equal(a.local_thickness_sparse(m, cap=6.0), b.local_thickness_sparse(m, cap=6.0))


def test_blocks_longer_than_the_gpu_limit_are_tiled():
    """A slab with one side above 1290 voxels: the GPU distance transform
    fails with an illegal memory access and the session is lost (what happened
    before version 1.3).  The backend cuts it into tiles instead."""
    m = structure((24, 1400, 40), 2, seed=2)
    old = FakeCuPy()
    with pytest.raises(FakeCUDAError):
        old.edt(m)                                             # the whole slab at once
    assert old.dead
    fake = FakeCuPy()
    gpu = simulated_backend(fake, gpu_tile=64)
    cpu = Backend("cpu")
    assert (gpu.closing(m, 3.0) == cpu.closing(m, 3.0)).all()
    assert np.abs(gpu.capped_edt(m, 6.0) - cpu.capped_edt(m, 6.0)).max() < 1e-4
    assert max(fake.edt_calls) <= 64 and not fake.dead and gpu.describe()["gpu_share"] == 1.0
    # an undivided distance transform of such an array goes to the CPU, with the reason recorded
    assert np.allclose(gpu.edt(m), cpu.edt(m), atol=1e-4) and not fake.dead
    assert "undivided block longer than 1024 voxels" in gpu.stats["cpu_reasons"]


def test_out_of_memory_uses_smaller_tiles_and_keeps_the_gpu():
    m = structure((60, 90, 70), seed=5)
    cpu = Backend("cpu")
    fake = FakeCuPy(free_gb=1.0)
    gpu = simulated_backend(fake, gpu_tile=64)
    fake.fail_next = FakeOutOfMemoryError("Out of memory allocating 1,000 bytes")
    assert (gpu.dilate(m, 2.0) == cpu.dilate(m, 2.0)).all()
    assert gpu.stats["gpu_oom_retries"] == 1 and gpu.gpu_disabled is None and gpu.name == "gpu"
    assert gpu.stats["cpu_voxels"] == 0 and min(fake.edt_calls) < 64      # repeated with smaller tiles, on the GPU


def test_gpu_shared_with_another_program():
    """Tiles are sized from the memory that is free at that moment; if another
    program occupies the card the operation runs on the CPU and the GPU is
    used again as soon as memory is free - it is never switched off."""
    m = structure((60, 90, 70), seed=6)
    cpu = Backend("cpu")
    fake = FakeCuPy(free_gb=12.0)
    gpu = simulated_backend(fake, gpu_tile="auto")
    assert gpu._tile_side(10) == 640
    fake.free = 2.0 * 2**30                                    # another program takes most of the memory
    side = gpu._tile_side(10)
    assert side == 320 and GPU_BYTES_PER_VOXEL * side ** 3 <= 0.6 * fake.free
    fake.free = 0.1 * 2**30                                    # ... and now nearly all of it
    assert (gpu.erode(m, 2.0) == cpu.erode(m, 2.0)).all()
    assert gpu.stats["gpu_voxels"] == 0 and "GPU memory occupied" in gpu.stats["cpu_reasons"]
    assert gpu.gpu_disabled is None and gpu.name == "gpu"
    fake.free = 12.0 * 2**30                                   # the other program has finished
    gpu._gpu_busy_until = 0.0                                  # (the backend looks again after two minutes)
    assert (gpu.erode(m, 2.0) == cpu.erode(m, 2.0)).all() and gpu.stats["gpu_voxels"] == m.size


def test_lost_gpu_session_finishes_on_the_cpu():
    m = structure((60, 90, 70), seed=7)
    cpu = Backend("cpu")
    fake = FakeCuPy()
    gpu = simulated_backend(fake, gpu_tile=64)
    fake.fail_next = FakeCUDAError("cudaErrorIllegalAddress: an illegal memory access was encountered")
    fake.dead = True
    assert (gpu.closing(m, 2.0) == cpu.closing(m, 2.0)).all()
    assert gpu.gpu_disabled and gpu.name == "cpu" and gpu.describe()["gpu_share"] == 0.0
    # an error that leaves the session intact only moves that operation to the CPU
    fake2 = FakeCuPy()
    gpu2 = simulated_backend(fake2, gpu_tile=64)
    fake2.fail_next = ValueError("something else")
    assert (gpu2.dilate(m, 2.0) == cpu.dilate(m, 2.0)).all() and gpu2.gpu_disabled is None and gpu2.name == "gpu"
    before = gpu2.stats["gpu_voxels"]
    assert (gpu2.dilate(m, 2.0) == cpu.dilate(m, 2.0)).all() and gpu2.stats["gpu_voxels"] - before == m.size


def test_gpu_selection(monkeypatch):
    monkeypatch.setenv("BONECANALNET_SIMULATE_GPU", "n=3,free_gb=4")
    assert [g["id"] for g in G.select("all")] == ["0", "1", "2"]
    assert [g["id"] for g in G.select("2,0")] == ["2", "0"] and [g["id"] for g in G.select([1])] == ["1"]
    with pytest.raises(ValueError):
        G.select("5")
    assert G.probe()["ok"]


SMALL = dict(shape=(250, 150, 160), scale=0.85)
FAST = dict(anatomy="knee", n_bones="auto", voxel_size=0.05, unit="mm", closing_radius=0.5, region_axial_step=0.4,
            region_shell_depth=0.3, snow=False, make_3d=False, n_bootstrap=10, save_labels=False)


@pytest.fixture(scope="module")
def scans(tmp_path_factory):
    d = tmp_path_factory.mktemp("gpu_scans")
    rows = []
    for i, cond in enumerate(["control", "control", "treated", "treated"]):
        name = f"{cond[0].upper()}{i + 1}"
        make_knee_ct(KneeParams(seed=30 + i, side=["left", "right"][i % 2], bvtv=0.34, **SMALL), d, name)
        rows.append({"specimen": name, "volume": str(d / f"{name}.tif"), "condition": cond})
    pd.DataFrame(rows).to_csv(d / "manifest.csv", index=False)
    return d


def _backend(root, spec):
    return json.loads((root / "specimens" / spec / "run.json").read_text(encoding="utf-8"))["backend"]


def test_study_on_two_gpus_one_process_per_specimen(scans, tmp_path, monkeypatch):
    """Two simulated GPUs, two workers: every specimen runs in a process of
    its own that is bound to one GPU, both GPUs are used, and the results are
    those of the CPU."""
    monkeypatch.setenv("BONECANALNET_SIMULATE_GPU", "n=2,free_gb=1")
    events = []
    r = ST.run_study(scans / "manifest.csv", tmp_path / "gpu", Config(device="gpu", gpu_tile=160, **FAST), group="condition", jobs=2,
                     quiet=True, progress=lambda *a: events.append(a))
    man = pd.read_csv(r["manifest"])
    assert (man.status == "ok").all() and set(man.device) == {"cuda:0", "cuda:1"} and r["gpus"] == ["0", "1"]
    assert (man.gpu_share > 0.5).all()
    for sp in man.specimen:
        b = _backend(tmp_path / "gpu", sp)
        assert b["backend"] == "gpu" and b["gpu_disabled"] is None and b["gpu_tiles"] > 0
    assert any(e[0] == "specimens" and "GPU" in e[3] for e in events)          # progress names the specimen and its GPU
    monkeypatch.delenv("BONECANALNET_SIMULATE_GPU")
    ST.run_study(scans / "manifest.csv", tmp_path / "cpu", Config(device="cpu", **FAST), group="condition", quiet=True)
    for sp in man.specimen:
        a = pd.read_csv(tmp_path / "gpu" / "specimens" / sp / "summary.csv")
        b = pd.read_csv(tmp_path / "cpu" / "specimens" / sp / "summary.csv")
        num = a.select_dtypes("number").columns
        assert list(a.bone) == list(b.bone)
        assert np.allclose(a[num].to_numpy(float), b[num].to_numpy(float), rtol=2e-3, atol=1e-6, equal_nan=True), sp


def test_a_crashed_worker_does_not_stop_the_study(scans, tmp_path, monkeypatch):
    """A worker that dies (as with a crash inside a GPU driver) is started
    again, finally on the CPU; the other specimens are not affected."""
    monkeypatch.setenv("BONECANALNET_SIMULATE_GPU", "n=1,free_gb=1")
    monkeypatch.setenv("BONECANALNET_TEST_CRASH", "C2")
    man = pd.read_csv(scans / "manifest.csv").iloc[:2]
    cfg = Config(device="gpu", gpu_tile=160, **FAST).to_dict()
    jobs = [(r.volume, str(tmp_path / r.specimen), cfg, r.specimen) for r in man.itertuples()]
    res = {r[0]: r for r in PA.run_jobs(jobs, 1, ["0"], quiet=True)}
    assert res["C1"][1] == "ok" and res["C1"][2] == ""
    assert res["C2"][1] == "ok" and "on the CPU after two failed attempts on the GPU" in res["C2"][2]
    assert json.loads((tmp_path / "C1" / "run.json").read_text())["backend"]["backend"] == "gpu"
    assert json.loads((tmp_path / "C2" / "run.json").read_text())["backend"]["backend"] == "cpu"
