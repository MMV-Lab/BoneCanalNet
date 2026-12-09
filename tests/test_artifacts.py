"""Problems found in a study of ten real knee scans:
a placeholder image inside the stack, air that has the padding value, pore
space away from the bone, and femur and tibia that are one piece of bone."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from bonecanalnet import ctseg as CT, segment as S
from bonecanalnet.backend import Backend
from bonecanalnet.config import Config
from bonecanalnet.phantom import KneeParams, make_knee_ct


@pytest.fixture(scope="module")
def scan():
    ct, truth = make_knee_ct(KneeParams(shape=(160, 96, 104), scale=0.55, seed=3, holder=False, pad=False), None)
    return ct


def _placeholder(kind, scan, rng):
    shape = scan.shape[1:]
    if kind == "white":
        return np.full(shape, 65535, scan.dtype)
    if kind == "black":
        return np.zeros(shape, scan.dtype)
    if kind == "text":                                   # grey image with some "writing"
        a = np.full(shape, 9000, scan.dtype)
        a[10:16, 8:70] = 0
        a[22:26, 8:40] = 0
        return a
    if kind == "projection":                             # a radiograph of the whole specimen
        p = scan.astype(np.float32).mean(axis=0)
        return (p / p.max() * 40000).astype(scan.dtype)
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["white", "black", "text", "projection"])
def test_placeholder_slice_in_a_grey_scan_is_found_and_repaired(scan, kind):
    rng = np.random.default_rng(0)
    assert CT.find_artifact_slices(scan) == []                       # a clean scan: nothing
    v = scan.copy()
    v[71] = _placeholder(kind, scan, rng)
    bad = v[71].copy()                                   # an array in memory is repaired in place
    runs = CT.find_artifact_slices(v)
    assert [(a, b) for a, b, _ in runs] == [(71, 71)] and runs[0][2] > 8
    fixed, rec = CT.repair_slices(v, Config())
    assert rec == [{"first": 71, "last": 71, "strength": rec[0]["strength"]}]
    # the repaired slice is close to the true one (noise aside), and the threshold sees a normal scan again
    err = np.abs(fixed[71].astype(float) - scan[71].astype(float)).mean()
    assert err < 0.3 * np.abs(bad.astype(float) - scan[71].astype(float)).mean()
    assert CT.find_artifact_slices(fixed) == []


def test_runs_ends_and_several_placeholders(scan):
    v = scan.copy()
    v[30:33] = 65535                                     # three in a row
    v[100] = 0
    v[0] = 65535                                         # the first slice
    v[-1] = 0                                            # and the last
    runs = [(a, b) for a, b, _ in CT.find_artifact_slices(v)]
    assert runs == [(0, 0), (30, 32), (100, 100), (159, 159)]
    fixed, rec = CT.repair_slices(v, Config())
    assert len(rec) == 4 and CT.find_artifact_slices(fixed) == []
    assert np.array_equal(fixed[0], fixed[1]) and np.array_equal(fixed[-1], fixed[-2])
    # a run longer than `repair_max_run` is left alone (it cannot be interpolated)
    w = scan.copy(); w[60:72] = 65535
    assert CT.find_artifact_slices(w, max_run=6) == []
    # switched off
    assert CT.repair_slices(v, Config(repair_slices=False))[1] == []


def test_real_abrupt_changes_are_not_repaired():
    """A sawn-off bone and the edge of a holder change the image from one
    slice to the next, but only once: the volume does not continue behind."""
    m = np.zeros((120, 64, 64), np.uint8)
    yy, xx = np.mgrid[:64, :64]
    ring = (np.hypot(yy - 32, xx - 32) < 20) & (np.hypot(yy - 32, xx - 32) > 14)
    m[40:] = ring                                        # the bone starts with a flat cut at slice 40
    m[:15, 5:60, 5:9] = 1                                # a holder that ends at slice 15
    assert CT.find_artifact_slices(m) == []
    m2 = m.copy(); m2[80] = 1                            # a sheet of "bone" across the scan
    assert [(a, b) for a, b, _ in CT.find_artifact_slices(m2)] == [(80, 80)]
    fixed, rec = CT.repair_slices(m2, Config())
    assert np.array_equal(fixed, m) and rec[0]["first"] == 80


def test_repair_does_not_change_the_file(tmp_path):
    m = np.zeros((40, 32, 32), np.uint8)
    m[:, 10:20, 10:20] = 1
    m[17] = 1
    np.save(tmp_path / "mask.npy", m)
    vol = np.load(tmp_path / "mask.npy", mmap_mode="r")
    fixed, rec = CT.repair_slices(vol, Config())
    assert rec and fixed[17].sum() == 100 and np.load(tmp_path / "mask.npy")[17].sum() == 32 * 32


def test_wall_is_the_outside_of_a_convex_scanned_region():
    yy, xx = np.mgrid[:80, :80]
    disc = np.hypot(yy - 39.5, xx - 39.5) <= 38
    wall = np.repeat(~disc[None], 30, axis=0)
    clean, rec = CT._clean_wall(wall.copy(), 0)
    assert rec["wall"] == "used" and rec["convexity"] > 0.97 and (clean == wall).mean() > 0.99
    # a few constant blocks of air reach into the scanned region: the wall stays convex
    w2 = wall.copy(); w2[:, 38:42, 60:80] = True
    clean2, rec2 = CT._clean_wall(w2, 0)
    assert rec2["wall"] == "used" and not clean2[:, 38:42, 60:70].any()
    # air has the padding value: only the specimen is "scanned" -> no wall
    rng = np.random.default_rng(0)
    blob = ndi.gaussian_filter(rng.standard_normal((30, 80, 80)), 6) > 0.02
    blob &= disc
    w3 = ~blob
    clean3, rec3 = CT._clean_wall(w3, 0)
    assert rec3["wall"].startswith("not used") and not clean3.any()


def test_enclosed_void_must_touch_the_bone():
    """A pocket between the wall of the scanned region and a speck of debris
    is not pore space of the bone."""
    comp = np.zeros((80, 80, 80), np.uint8)
    zz, yy, xx = np.mgrid[:80, :80, :80]
    r = np.sqrt((zz - 40) ** 2 + (yy - 40) ** 2 + (xx - 30) ** 2)
    comp[(r < 20) & (r > 15)] = S.BONE                               # a closed shell: the bone
    wall = np.zeros(comp.shape, bool)
    wall[:, :, 62:] = True                                           # the scanned region ends at x = 62 ...
    wall[30:50, 30:50, 56:62] = True
    wall[34:46, 34:46, 56:60] = False                                # ... with a pocket in it, closed by debris
    comp[34:46, 34:46, 55] = S.OTHER
    roi = S.BoneROI(1, "tibia", (slice(0, 80),) * 3, int((comp == S.BONE).sum()), [])
    S.tissue_envelope(comp, roi, Config(closing_radius="3vox", envelope_slice_fill=False), Backend("cpu"), wall)
    void = comp == S.VOID
    assert void[40, 40, 30] and not void[40, 40, 56:60].any()        # the cavity of the bone, not the pocket
    assert abs(void.sum() - (r <= 15).sum()) < 0.02 * (r <= 15).sum()


def _tube(shape, cy, cx, r_out, r_in, z0, z1):
    zz, yy, xx = np.mgrid[:shape[0], :shape[1], :shape[2]]
    d = np.hypot(yy - cy, xx - cx)
    return (d <= r_out) & (d >= r_in) & (zz >= z0) & (zz < z1)


def _fused_knee(bridge=True, one_tube=False):
    shape = (236, 84, 96)
    tibia = _tube(shape, 42, 40, 16, 11, 4, 112)
    femur = _tube(shape, 42, 40, 17, 12, 118, 232)
    for z0, z1 in ((4, 7), (109, 112), (118, 121), (229, 232)):       # end plates: closed shells
        tibia |= _tube(shape, 42, 40, 16, 0, z0, z1) if z0 < 115 else False
        femur |= _tube(shape, 42, 40, 17, 0, z0, z1) if z0 > 115 else False
    vol = tibia | femur
    if bridge:
        vol[110:120, 41:43, 39:41] = True                             # femur and tibia joined by a strut two voxels thick
    if one_tube:
        vol = _tube(shape, 42, 40, 16, 0, 4, 232)                     # ... or one solid piece of bone from end to end
    fibula = _tube(shape, 42, 70, 4.5, 0, 4, 110)                    # about 7 % of femur + tibia: more than 5 %
    zz, yy, xx = np.mgrid[:shape[0], :shape[1], :shape[2]]
    patella = (zz - 150) ** 2 + (yy - 14) ** 2 + (xx - 40) ** 2 < 49
    return (vol | fibula | patella).astype(np.uint8), tibia, femur, fibula


def test_femur_and_tibia_joined_by_bone_are_separated_and_the_fibula_is_not_a_main_bone():
    vol, tibia, femur, fibula = _fused_knee()
    assert fibula.sum() > 0.05 * (tibia.sum() + femur.sum())          # the case that went wrong: the fibula passed for the second bone
    cfg = Config(anatomy="knee", n_bones="auto", label_coarse_factor=1, closing_radius="4vox", detach_fibula=False)
    rois, nearest, c, info = S.find_bones(vol, cfg, Backend("cpu"))
    assert [r.name for r in rois] == ["femur", "tibia"] and "fibula" in info["bones_found"]
    assert info["split_details"][0]["erosion_vox"] >= 1.0
    by = {r.name: r for r in rois}
    assert by["femur"].bbox[0].start > 100 and by["tibia"].bbox[0].stop < 135      # the right halves, not the fibula
    assert abs(by["femur"].coarse_voxels - femur.sum()) < 0.1 * femur.sum() and abs(by["tibia"].coarse_voxels - tibia.sum()) < 0.1 * tibia.sum()
    # one solid piece: no erosion separates it - the specimen is refused, not analysed under wrong names
    vol2 = _fused_knee(one_tube=True)[0]
    with pytest.raises(RuntimeError, match="could not be separated"):
        S.find_bones(vol2, cfg, Backend("cpu"))
