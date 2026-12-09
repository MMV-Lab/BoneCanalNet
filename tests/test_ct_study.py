"""Raw CT input, knee anatomy, regional statistics and the study workflow."""
import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import ndimage as ndi

from bonecanalnet import ctseg, study as ST
from bonecanalnet.backend import Backend
from bonecanalnet.config import Config
from bonecanalnet.phantom import KneeParams, make_knee_ct
from bonecanalnet.pipeline import run

FAST = dict(anatomy="knee", n_bones="auto", voxel_size=0.05, unit="mm", closing_radius=0.5, region_axial_step=0.4,
            region_shell_depth=0.3, snow=False, make_3d=False, n_bootstrap=10)
SMALL = dict(shape=(250, 150, 160), scale=0.85)


def _shell(wet):
    """Hollow bone sphere (grey 1.0) with marrow (0.38) or air (0.10) inside, in air; blurred, noisy, zero padding at the corners."""
    z, y, x = np.mgrid[:96, :96, :96].astype(np.float32) - 47.5
    r = np.sqrt(z ** 2 + y ** 2 + x ** 2)
    g = np.full(r.shape, 0.10, np.float32)
    g[r < 30] = 1.0
    g[r < 22] = 0.38 if wet else 0.10
    g = ndi.gaussian_filter(g, 0.8) + np.random.default_rng(0).normal(0, 0.04, r.shape).astype(np.float32)
    ct = (g * 20000 + 2000).astype(np.uint16)
    ct[(np.abs(y) + np.abs(x)) > 78] = 0
    return ct, (r < 30) & (r >= 22)


def test_threshold_follows_the_class_next_to_bone():
    for wet, expect in ((True, 0.5 * (1.0 + 0.38)), (False, 0.5 * (1.0 + 0.10))):
        ct, truth = _shell(wet)
        info = ctseg.auto_threshold(ct, Config())
        assert info["padding_value"] == 0
        assert len(info["classes_below_bone"]) == (2 if wet else 1)
        assert abs(info["threshold"] - (expect * 20000 + 2000)) < 0.04 * 20000
        m, _ = ctseg.classify_slab(ct, 0, ct.shape[0], info)
        m &= ct != 0
        assert 2 * (m & truth).sum() / (m.sum() + truth.sum()) > 0.95
    # a global Otsu threshold would sit between air and everything else in the wet case
    ct, _ = _shell(True)
    info = ctseg.auto_threshold(ct, Config())
    assert info["threshold_global_otsu"] < info["threshold"] - 0.1 * 20000


def test_xtekct_sidecar_and_raw_volume(tmp_path):
    a = (np.random.default_rng(0).random((6, 5, 4)) * 100).astype(np.float32)
    a.tofile(tmp_path / "scan.vol")
    (tmp_path / "scan.xtekct").write_text("[XTekCT]\nName=scan\nVoxelsX=4\nVoxelSizeX=0.05\nVoxelsY=5\nVoxelSizeY=0.05\nVoxelsZ=6\nVoxelSizeZ=0.05\nUnits=mm\n")
    meta = ctseg.scan_metadata(tmp_path / "scan.vol")
    assert meta["shape_zyx"] == (6, 5, 4) and meta["voxel_size"] == 0.05 and meta["unit"] == "mm"
    v = ctseg.load_grey(tmp_path / "scan.vol", Config())
    assert v.shape == (6, 5, 4) and np.allclose(v, a)
    assert not ctseg.looks_binary(v) and ctseg.looks_binary((a > 50).astype(np.uint8))


def test_low_density_object_is_not_a_bone():
    from bonecanalnet import segment as S
    vol = np.zeros((60, 60, 60), np.uint8)
    vol[5:30, 5:30, 5:30] = 1          # bone
    vol[35:58, 35:58, 35:58] = 1       # holder: in the mask, but much less dense
    grey = np.zeros((15, 15, 15), np.float32)
    grey[1:8, 1:8, 1:8] = 1.0
    grey[9:15, 9:15, 9:15] = 0.55
    aux = {"grey": grey, "stride": 4, "wall": None, "info": {"bone_is_bright": True, "threshold": 0.5, "mode_bone": 1.0}}
    rois, _, _, info = S.find_bones(vol, Config(n_bones="auto", label_coarse_factor=1, closing_radius="3vox"), Backend("cpu"), aux)
    assert len(rois) == 1 and len(info["excluded_objects"]) == 1


@pytest.fixture(scope="module")
def knees(tmp_path_factory):
    d = tmp_path_factory.mktemp("knee")
    out = {}
    for side in ("right", "left"):
        ct, truth = make_knee_ct(KneeParams(seed=3, side=side, tilt_deg=(14.0, -9.0) if side == "right" else (-11.0, 16.0),
                                            effect_delta=-0.30, effect_side="medial", **SMALL), d, side)
        run(d / f"{side}.tif", d / f"out_{side}", Config(**FAST))
        out[side] = truth
    return d, out


def test_knee_ct_is_segmented_named_and_sealed(knees):
    d, truth = knees
    for side in ("right", "left"):
        meta = json.loads((d / f"out_{side}" / "run.json").read_text())
        assert meta["input_kind"] == "ct"
        seg = meta["segmentation"]                                  # air fills most of the scan: bone is still the brightest class
        assert len(seg["classes_below_bone"]) == 2 and abs(seg["mode_bone"] - 21500) < 1500 and seg["denoise_sigma_vox"] == 0.5
        assert meta["bones"]["naming"].startswith("by landmarks") and meta["bones"]["bones"] == ["femur", "tibia"]
        m = tifffile.imread(d / f"out_{side}" / "segmentation" / "bone_mask.tif") > 0
        tb = truth[side]["bone"]
        assert 2 * (m & tb).sum() / (m.sum() + tb.sum()) > 0.95
        qc = {q["bone"]: q for q in meta["qc"]}
        assert qc["femur"]["open_end_sealed"]                       # sawn-off shaft: marrow cavity sealed by cross-section filling
        assert qc["tibia"]["scan_edge_closed"]                      # leaves the scanned region: closed by the scan edge
        assert all(q["frame"]["frame_quality"] == "anatomical" and q["frame"]["joint_sign"] != 0 for q in meta["qc"])
        s = pd.read_csv(d / f"out_{side}" / "summary.csv").set_index("bone")
        idx = truth[side]["index"]
        for b, k in (("femur", 1), ("tibia", 2)):                   # the envelope encloses the whole bone incl. marrow cavity
            assert abs(s.loc[b, "TV"] / 0.05 ** 3 - (idx == k).sum()) / (idx == k).sum() < 0.08


def test_sectors_mean_the_same_in_left_and_right_knees(knees):
    """The phantom has almost no trabecular bone on the medial side of the proximal
    tibia.  The medial sectors must show it in the left and in the right knee."""
    from bonecanalnet import regions as RG
    d, _ = knees
    for side in ("right", "left"):
        r = pd.read_csv(d / f"out_{side}" / "tables" / "regions.csv")
        r = r[(r.bone == "tibia") & (r.zone == "inner") & (r.ax >= 1) & (r.ax <= 2)]
        v = RG.derive(r, ["sector"]).set_index("sector").bone_fraction
        medial, lateral = v.loc[[5, 6, 7]].mean(), v.loc[[1, 2, 3]].mean()     # posteromedial..anteromedial vs anterolateral..posterolateral
        assert medial < lateral - 0.15, (side, medial, lateral)


def test_epiphyses_detached_by_the_growth_plate_are_joined(tmp_path):
    """Rodent growth plates are not mineralised: the epiphysis is a separate piece in CT."""
    ct, truth = make_knee_ct(KneeParams(seed=5, growth_plate=7.0, tilt_deg=(12.0, -15.0), **SMALL), tmp_path, "gp")
    s = run(tmp_path / "gp.tif", tmp_path / "out", Config(**FAST)).set_index("bone")
    meta = json.loads((tmp_path / "out" / "run.json").read_text())
    assert meta["bones"]["epiphyses_joined"] == 2 and meta["bones"]["naming"].startswith("by landmarks")
    assert all(q["pieces"] == 2 and q["frame"]["frame_quality"] == "anatomical" for q in meta["qc"])
    for b, k in (("femur", 1), ("tibia", 2)):                       # epiphysis, growth plate and shaft are one bone
        true = (truth["index"] == k).sum()
        assert abs(s.loc[b, "TV"] / 0.05 ** 3 - true) / true < 0.08


def test_max_statistic_permutation_test():
    rng = np.random.default_rng(0)
    A, B = rng.normal(0, 1, (6, 40)), rng.normal(0, 1, (6, 40))
    B[:, 7] += 4.0
    t, p, p_fwe, n = ST.max_t_test(A, B)
    assert n == 924 and p_fwe[7] < 0.05 and (np.delete(p_fwe, 7) > 0.05).all()
    assert (p_fwe >= p - 1e-12).all()
    # false-positive rate under the null: at most a few of 200 repetitions have any corrected p < 0.05
    hits = sum((ST.max_t_test(rng.normal(0, 1, (5, 30)), rng.normal(0, 1, (5, 30)))[2] < 0.05).any() for _ in range(200))
    assert hits <= 20
    # equivalence test
    a, b = rng.normal(10, 0.2, 8), rng.normal(10.05, 0.2, 8)
    assert ST.tost_p(a, b, 1.0) < 0.05 and ST.tost_p(a, b + 3, 1.0) > 0.5
    assert ST.sign_flip_p(np.array([1.0, 1.2, 0.9, 1.1, 1.3, 0.8, 1.0, 1.1])) < 0.02


def test_study_workflow(tmp_path):
    rng = np.random.default_rng(1)
    rows = []
    for cond, delta in (("control", 0.0), ("treated", -0.14)):
        for i in range(3):
            name = f"{cond[0].upper()}{i + 1}"
            make_knee_ct(KneeParams(seed=int(rng.integers(1e9)), side=["left", "right"][i % 2], tilt_deg=tuple(rng.uniform(-15, 15, 2)),
                                    bvtv=float(rng.normal(0.34, 0.01)), effect_delta=delta, **SMALL), tmp_path / "scans", name)
            rows.append({"specimen": name, "volume": str(tmp_path / "scans" / f"{name}.tif"), "condition": cond})
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    r = ST.run_study(tmp_path / "manifest.csv", tmp_path / "study", Config(save_labels=False, **FAST), group="condition")
    root = tmp_path / "study"
    for f in ("condition_control/condition_report.html", "condition_control/regional_map_3d.html", "condition_treated/condition_report.html",
              "comparison/comparison_report.html", "comparison/difference_map_3d.html", "comparison/whole_bone_tests.csv",
              "comparison/regional_tests_map_all.csv", "manifest_analysed.csv"):
        assert (root / f).exists(), f
    # the methods are not copied next to the reports: every report links to docs/METHODS.html of the repository
    assert not list(root.rglob("METHODS.*"))
    for f in ("condition_control/condition_report.html", "comparison/comparison_report.html"):
        assert "docs/METHODS.html" in (root / f).read_text(encoding="utf-8") and "/docs/METHODS.html#sec-4" in (root / f).read_text(encoding="utf-8")
    c = r["compare"]
    assert c["ref"] == "control" and c["other"] == "treated" and c["n_labelings"] == 20
    t = c["regional"]["axial"]
    bf = t[(t.bone == "tibia") & (t.descriptor == "bone_fraction")].set_index("ax")
    assert bf.loc[1:2, "diff_pct"].mean() < -5                     # less bone near the joint of the tibia in "treated"
    assert abs(bf.loc[8:, "diff_pct"].mean()) < 5                  # and no difference in the shaft
    # a second call re-uses the finished analyses
    r2 = ST.run_study(tmp_path / "manifest.csv", tmp_path / "study", Config(save_labels=False, **FAST), group="condition")
    assert (pd.read_csv(r2["manifest"]).message == "analysis found - not repeated").all()
