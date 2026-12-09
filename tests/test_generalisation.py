"""Single-bone samples, whole-pore mode, fused bones, reference evaluation, cohort checks."""
import numpy as np
import pandas as pd
import pytest
import tifffile

from bonecanalnet.backend import Backend
from bonecanalnet.config import Config
from bonecanalnet.phantom import PhantomParams, make_phantom
from bonecanalnet.pipeline import run
from bonecanalnet import segment as S

FAST = dict(make_3d=False, snow=False, n_bootstrap=10, closing_radius="10vox")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("gen")
    P = PhantomParams(shape=(416, 206, 180), seed=5, r_long=2.3, r_circ=1.7, r_rad=1.9, dz=22, dc=18, r_lacuna=1.5)
    vol, lab, truth = make_phantom(P, d, "three")
    one = np.where(lab // 16 == 1, vol, 0).astype(np.uint8)          # humerus only
    tifffile.imwrite(d / "one.tif", one)
    pores = (((lab % 16) >= 2) & ((lab % 16) <= 4)).astype(np.uint8) * 3    # reference: all internal void
    tifffile.imwrite(d / "pores.tif", pores)
    return d, lab


def test_sparse_local_thickness_matches_dense():
    from scipy.ndimage import gaussian_filter
    im = gaussian_filter(np.random.default_rng(0).standard_normal((70, 80, 90)), 3) > 0
    be = Backend("cpu"); be.slab = 20
    ref = be.local_thickness(be.edt(im), chunk=10 ** 6)[im]
    v = be.local_thickness_sparse(im, cap=32.0)
    assert np.abs(v - ref).max() < 0.7 and np.abs(v - ref).mean() < 0.02
    zz, yy, xx = np.mgrid[:100, :100, :100]                     # a cavity far larger than the cap
    ph = ((zz - 50) ** 2 + (yy - 50) ** 2 + (xx - 50) ** 2 < 38 ** 2) | ((yy - 50) ** 2 + (xx - 50) ** 2 < 4 ** 2)
    ref = be.local_thickness(be.edt(ph), chunk=10 ** 6)[ph]
    v = be.local_thickness_sparse(ph, cap=8.0, coarse_target=2e5)
    assert abs(v.max() - ref.max()) < 1.5 and np.abs(v - ref).mean() < 0.5
    assert np.abs(v - ref)[ref < 6].max() < 1e-3               # small pores are exact


def test_sparse_skan_skeleton_equals_image_skeleton():
    import skan
    from skimage.morphology import skeletonize
    from scipy.ndimage import gaussian_filter
    from bonecanalnet.skeleton import sparse_skeleton
    im = gaussian_filter(np.random.default_rng(1).standard_normal((50, 60, 70)), 2.5) > 0.2
    sk = skeletonize(im).astype(bool)
    vals = np.where(sk, 1.5, 0).astype(np.float32)
    a = skan.Skeleton(vals, keep_images=False)
    b = sparse_skeleton(np.argwhere(sk), vals[sk], sk.shape)
    assert a.n_paths == b.n_paths
    assert np.allclose(np.sort(a.path_lengths()), np.sort(b.path_lengths()))
    assert np.array_equal(np.sort(a.degrees), np.sort(b.degrees))


def test_fused_bones_are_separated_at_a_thin_bridge():
    zz, yy, xx = np.mgrid[:70, :70, :130]
    def shell(cx):
        r = np.sqrt((zz - 35) ** 2 + (yy - 35) ** 2 + (xx - cx) ** 2)
        return (r < 26) & (r > 18)
    vol = (shell(34) | shell(92)).astype(np.uint8)
    vol[34:36, 34:36, 58:68] = 1                                  # bridge, 2 voxels thick
    cfg = Config(n_bones=2, bone_names=["a", "b"], label_coarse_factor=2, closing_radius="4vox")
    rois, nearest, c, info = S.find_bones(vol, cfg, Backend("cpu"))
    assert len(rois) == 2 and info["split_method"] == "fine erosion"
    left, right = nearest[17, 17, 10], nearest[17, 17, 55]
    assert left != right and left > 0 and right > 0
    assert Config(n_bones="auto").n_bones == "auto"
    rois, _, _, info = S.find_bones(vol, Config(n_bones="auto", label_coarse_factor=2, closing_radius="4vox"), Backend("cpu"))
    assert len(rois) == 1                                         # fused bones are one component for "auto"


def test_single_bone_and_auto_count(data):
    d, lab = data
    s = run(d / "one.tif", d / "out_one", Config(n_bones=1, bone_names=["humerus"], **FAST))
    assert list(s.bone) == ["humerus", "all"]
    assert s.loc[s.bone == "humerus", "Ma.V"].iloc[0] == 0        # default: whole internal pore space
    assert s.loc[s.bone == "humerus", "Po.V"].iloc[0] > 0
    s2 = run(d / "one.tif", d / "out_auto", Config(n_bones="auto", bone_names=["humerus"], **FAST))
    assert list(s2.bone) == ["humerus", "all"]
    assert (d / "out_one" / "report.html").exists()


def test_evaluation_against_reference_pores(data):
    from bonecanalnet.evaluate import run as evaluate
    d, lab = data
    run(d / "three.tif", d / "out_three", Config(**FAST))
    r = evaluate(d / "out_three", d / "pores.tif", reference_analysis=True)
    v = r["voxel"].set_index(["bone", "pipeline_set"])
    assert v.loc[("all", "analysed pores (network + closed + macro)"), "dice"] > 0.97
    desc = r["descriptors"]
    row = desc[(desc.bone == "all") & (desc.descriptor == "Po.V")].iloc[0]
    assert abs(row.difference_pct) < 5
    assert (d / "out_three" / "evaluation" / "evaluation.html").exists()


def test_cohort_requires_the_same_bones(data, tmp_path):
    from bonecanalnet.cohort import run as cohort
    d, _ = data
    man = pd.DataFrame({"specimen": ["A1", "A2", "B1", "B2"],
                        "output_dir": [str(d / "out_one"), str(d / "out_auto"), str(d / "out_one"), str(d / "out_three")],
                        "group": ["a", "a", "b", "b"]})
    man.to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(ValueError, match="same bones"):
        cohort(tmp_path / "m.csv", tmp_path / "c1")
    r = cohort(tmp_path / "m.csv", tmp_path / "c2", allow_missing=True)
    assert set(r["summary"].bone) == {"humerus"}
    man.iloc[:3].assign(output_dir=str(d / "out_one")).to_csv(tmp_path / "m1.csv", index=False)   # single-bone study
    man1 = pd.DataFrame({"specimen": ["A1", "A2", "B1", "B2"], "output_dir": [str(d / "out_one")] * 2 + [str(d / "out_auto")] * 2,
                         "group": ["a", "a", "b", "b"]})
    man1.to_csv(tmp_path / "m2.csv", index=False)
    r = cohort(tmp_path / "m2.csv", tmp_path / "c3")
    assert (tmp_path / "c3" / "cohort_report.html").exists() and len(r["tests"])
