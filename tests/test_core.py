import sys
import types

import numpy as np
import pytest

from bonecanalnet.backend import Backend
from bonecanalnet.config import Config
from bonecanalnet import morphometry as M, segment as S


def blobs(shape=(60, 70, 80), seed=0, thr=0.0):
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    return gaussian_filter(rng.standard_normal(shape), 3) > thr * 0.01


def test_config_units():
    c = Config(voxel_size=2.0, unit="um")
    assert c.vox("15vox") == 15
    assert c.vox(30.0) == 15
    assert c.vox3(80.0) == 10
    with pytest.raises(KeyError):
        Config.from_dict({"not_a_key": 1})


def test_local_thickness_reference_and_chunking():
    lt_ref = pytest.importorskip("localthickness")
    im = blobs()
    be = Backend("cpu")
    d = be.edt(im)
    full = be.local_thickness(d, chunk=10 ** 6)
    assert np.allclose(full, lt_ref.local_thickness(im), atol=1e-4)
    assert np.allclose(be.local_thickness(d, chunk=16), full, atol=1e-4)


def test_local_thickness_cylinder():
    import edt
    img = np.ones((50, 41, 41), bool); img[:, 20, 20] = False
    be = Backend("cpu")
    for r in (2.0, 3.0, 5.0):
        cyl = edt.edt(img) <= r
        lt = be.local_thickness(be.edt(cyl))
        assert abs(lt[cyl].mean() - r) < 0.3


def test_morphology_by_edt():
    be = Backend("cpu")
    m = np.zeros((40, 40, 40), bool); m[10:30, 10:30, 10:30] = True
    hole = m.copy(); hole[18:22, 18:22, :] = False          # a tunnel through the cube
    assert be.closing(hole, 4)[20, 20, 20]
    assert not be.opening(hole, 12).any()
    assert be.opening(m, 3)[20, 20, 20]
    assert be.dilate(m, 2).sum() > m.sum() > be.erode(m, 2).sum()


def test_euler_and_betti():
    from skimage.measure import euler_number
    im = blobs(seed=3)
    assert M.euler_characteristic(im, chunk=7) == euler_number(im, connectivity=3)
    torus = np.zeros((20, 30, 30), bool)
    zz, yy, xx = np.mgrid[:20, :30, :30]
    torus[(np.sqrt((yy - 15) ** 2 + (xx - 15) ** 2) - 9) ** 2 + (zz - 10) ** 2 < 9] = True
    b = M.betti_numbers(torus)
    assert (b["b0"], b["b1"], b["b2"]) == (1, 1, 0)


def test_surface_area_sphere():
    zz, yy, xx = np.mgrid[:70, :70, :70]
    s = (zz - 35) ** 2 + (yy - 35) ** 2 + (xx - 35) ** 2 < 25 ** 2
    a = M.surface_area(s, chunk=16)
    assert abs(a / (4 * np.pi * 25 ** 2) - 1) < 0.05


def test_touching_bones_are_split():
    zz, yy, xx = np.mgrid[:60, :60, :110]
    a = (zz - 30) ** 2 + (yy - 30) ** 2 + (xx - 30) ** 2 < 22 ** 2
    b = (zz - 30) ** 2 + (yy - 30) ** 2 + (xx - 76) ** 2 < 22 ** 2
    vol = (a | b).astype(np.uint8)
    vol[28:32, 28:32, 48:58] = 1                              # bony bridge
    cfg = Config(n_bones=2, bone_names=["a", "b"], label_coarse_factor=1)
    rois, nearest, c, info = S.find_bones(vol, cfg, Backend("cpu"))
    assert len(rois) == 2 and info["split_applied"]


@pytest.mark.parametrize("blocked", [("resource",), ("resource", "psutil")])
def test_memory_tracking_without_unix_modules(monkeypatch, blocked):
    """Windows has no `resource` module: timing / memory tracking must still work."""
    import importlib
    for name in blocked:
        monkeypatch.setitem(sys.modules, name, None)      # makes `import name` raise ImportError
    import bonecanalnet.pipeline as P
    P = importlib.reload(P)
    cur, peak = P._memory()
    t = P.Timer()
    with t("stage"):
        pass
    assert len(t.rows) == 1 and t.rows[0]["seconds"] >= 0
    P.release_memory()
    assert cur != cur or cur > 0          # NaN (unknown) or a positive number, never an exception
    importlib.reload(P)
