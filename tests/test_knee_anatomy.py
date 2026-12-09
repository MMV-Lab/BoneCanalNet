"""Lessons from the first real knee scans (two murine knees):
bones that are separate at full resolution, a fibula fused to the tibia, knees
without a usable patella, bones that leave the volume, and scans that cover
different lengths of bone."""
import numpy as np
import pandas as pd
import pytest

from bonecanalnet import segment as S, study as ST
from bonecanalnet.backend import Backend
from bonecanalnet.orientation import BoneFrame


def tube(shape, centre, r_out, r_in, z0, z1, tilt=(0.0, 0.0)):
    zz, yy, xx = np.mgrid[:shape[0], :shape[1], :shape[2]]
    cy, cx = centre[0] + tilt[0] * (zz - z0), centre[1] + tilt[1] * (zz - z0)
    d = np.hypot(yy - cy, xx - cx)
    return (d <= r_out) & (d >= r_in) & (zz >= z0) & (zz < z1)


def test_fibula_fused_to_the_tibia_is_found():
    shape = (120, 70, 70)
    tibia = tube(shape, (35, 30), 16, 11, 0, 120)
    fibula = tube(shape, (35, 60), 4, 2, 0, 90, tilt=(0.0, -0.12))      # thin, converges and fuses with the tibia
    m = S._attached_fibula(tibia | fibula)
    assert m is not None
    assert (m & fibula).sum() > 0.6 * fibula.sum() and (m & tibia).sum() < 0.02 * tibia.sum()
    assert S._attached_fibula(tibia) is None
    # two condyles at the end of a femur are not a fibula
    femur = tibia.copy()
    zz, yy, xx = np.mgrid[:shape[0], :shape[1], :shape[2]]
    femur |= ((zz - 110) ** 2 + (yy - 35) ** 2 + (xx - 12) ** 2 < 100) | ((zz - 110) ** 2 + (yy - 35) ** 2 + (xx - 48) ** 2 < 100)
    assert S._attached_fibula(femur) is None


def _cloud(centre, axis, length, radius, n, rng):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    t = rng.uniform(-length / 2, length / 2, n)
    p = rng.normal(0, radius, (n, 3))
    p -= np.outer(p @ axis, axis)
    return np.asarray(centre, float) + np.outer(t, axis) + p


def _knee(rng, patella_size=400, bend=40.0):
    """Point clouds of a bent knee: tibia along z, femur tilted by ``bend`` towards +y, fibula behind the tibia."""
    b = np.radians(bend)
    pts = {1: _cloud((300 + 150 * np.cos(b), 100 + 150 * np.sin(b), 100), (np.cos(b), np.sin(b), 0), 300, 18, 3000, rng),      # femur (larger)
           2: _cloud((130, 100, 100), (1, 0, 0), 260, 16, 2500, rng),                                                        # tibia
           3: _cloud((120, 125, 112), (1, 0, 0), 200, 3, 300, rng),                                                          # fibula: behind (+y), a little to +x
           4: _cloud((330, 70, 100), (1, 0, 0), 30, 8, patella_size, rng),                                                   # patella: in front of the femur (-y)
           5: _cloud((300, 150, 100), (1, 0, 0), 12, 5, 60, rng)}                                                            # fabella: behind the femur
    return pts, {k: len(v) for k, v in pts.items()}


def test_knee_names_and_landmarks():
    rng = np.random.default_rng(0)
    pts, cnt = _knee(rng)
    names, notes, how, det = S._name_knee(pts, cnt)
    assert names == {1: "femur", 2: "tibia", 3: "fibula", 4: "patella"} and how == "by landmarks (fibula and patella)" and not notes
    assert 30 < det["flexion_deg"] < 50
    # a knee without patella: the largest small bone (a fabella) is not taken for it
    pts2 = {k: v for k, v in pts.items() if k != 4}
    pts2[6] = _cloud((290, 150, 85), (1, 0, 0), 12, 5, 45, rng)
    cnt2 = {k: len(v) for k, v in pts2.items()}
    names2, notes2, how2, det2 = S._name_knee(pts2, cnt2)
    assert "patella" not in names2.values() and names2[2] == "tibia" and how2 == "by landmarks (fibula)"
    # a "patella" on the inner side of the bent knee is refused
    pts3 = dict(pts); pts3[4] = _cloud((330, 140, 100), (1, 0, 0), 30, 8, 400, rng)
    names3, notes3, _, _ = S._name_knee({k: v for k, v in pts3.items() if k != 5}, {k: len(v) for k, v in pts3.items() if k != 5})
    assert "patella" not in names3.values() and any("inner side" in n for n in notes3)
    # the mounting of the scans overrules the landmarks, and a contradiction is reported
    names4, notes4, how4, _ = S._name_knee(pts, cnt, femur_towards="+z")
    assert names4[1] == "femur" and "confirmed" in how4 and not notes4
    names5, notes5, how5, _ = S._name_knee(pts, cnt, femur_towards="-z")
    assert names5[1] == "tibia" and any("contradict" in n for n in notes5)
    with pytest.raises(ValueError):
        S._name_knee(pts, cnt, femur_towards="up")
    # a fibula that is part of the tibia piece (found by `_attached_fibula`) names the tibia as well
    names6, _, how6, det6 = S._name_knee({k: v for k, v in pts.items() if k != 4}, {k: len(v) for k, v in pts.items() if k != 4}, fibula_of=(2, 3))
    assert names6[2] == "tibia" and det6["fibula"] == "attached to the tibia"


def test_anterior_from_the_bend_of_the_knee_matches_the_patella():
    rng = np.random.default_rng(1)
    pts, cnt = _knee(rng, bend=45.0)
    names = {1: "femur", 2: "tibia", 3: "fibula", 4: "patella"}
    with_pat, side_a = S._anatomy(pts, names, [1, 2], True, 45.0)
    no_pat, side_b = S._anatomy({k: v for k, v in pts.items() if k != 4}, {k: v for k, v in names.items() if k != 4}, [1, 2], True, 45.0)
    assert with_pat["femur"]["anterior_source"] == "patella" and no_pat["femur"]["anterior_source"] == "flexion"
    assert side_a["handedness"] == side_b["handedness"] and side_a["confidence"] > 0.15
    for bone, i in (("femur", 1), ("tibia", 2)):
        cen, e = S._axis_to(pts[i], with_pat[bone]["joint_ref"])
        a = S._perp(np.asarray(with_pat[bone]["anterior_ref"]) - cen, e)
        b = S._perp(np.asarray(no_pat[bone]["anterior_ref"]) - cen, e)
        assert a @ b > 0.7, bone                                   # the same front, within 45 degrees
        assert with_pat[bone]["lateral_sign"] == no_pat[bone]["lateral_sign"] != 0
    assert with_pat["femur"]["lateral_sign"] == -with_pat["tibia"]["lateral_sign"]      # the shafts point in opposite directions
    # a straight knee: the bend tells nothing, no anterior without patella
    straight, _ = S._anatomy({k: v for k, v in pts.items() if k != 4}, {k: v for k, v in names.items() if k != 4}, [1, 2], True, 8.0)
    assert straight["femur"]["anterior_ref"] is None
    # the frame uses the decision made for the whole specimen
    inside = np.zeros((60, 30, 30), bool); inside[5:55, 8:22, 8:22] = True
    fr = BoneFrame(inside, np.zeros(3), seed=0, scale=1)
    fr.orient(joint_ref=[70, 15, 15], anterior_ref=[30, 0, 15], lateral_ref=[30, 13, 16], anterior_source="flexion", lateral_sign=-1)
    assert fr.frame_quality == "anatomical (anterior from the bend of the knee)"
    e3 = fr.e3.copy()
    fr.orient(joint_ref=[70, 15, 15], anterior_ref=[30, 0, 15], lateral_ref=[30, 13, 16], anterior_source="flexion", lateral_sign=1)
    assert np.allclose(fr.e3, -e3)


def test_leak_check_of_a_bone_that_leaves_the_volume():
    """A shaft cut by a face of the volume is closed there by a lid; the leak
    check must repeat the lid, or it reports a leak that does not exist."""
    comp = np.zeros((160, 96, 96), np.uint8)
    t = tube(comp.shape, (48, 48), 34, 26, 40, 160)                 # open tube that runs out of the volume at z = 159
    zz, yy, xx = np.mgrid[:160, :96, :96]
    cap = (np.hypot(yy - 48, xx - 48) <= 34) & (zz >= 34) & (zz < 40)          # closed at the other end
    comp[t | cap] = S.BONE
    be = Backend("cpu")
    with_lid = S.envelope_stability(comp, 6.0, be, lids=[(0, 1)])
    without = S.envelope_stability(comp, 6.0, be)
    assert with_lid < 0.03 < without


def test_standard_stretch_ignores_how_much_shaft_was_scanned():
    """Two conditions with the same bone; one is scanned further along the
    shaft.  Whole-piece porosity differs, the standard stretch does not."""
    rng = np.random.default_rng(0)
    rows = []
    for cond, n_sl in (("a", 12), ("b", 20)):
        for i in range(4):
            for ax in range(n_sl + 2):
                complete = ax < n_sl
                n = 1000 if complete else (500 if ax == n_sl else 80)          # slanted end: two partial slices
                por = (0.3 if ax < 6 else 0.8) + rng.normal(0, 0.01)             # spongy near the joint, hollow shaft beyond
                rows.append({"specimen": f"{cond}{i}", "condition": cond, "bone": "tibia", "zone": "inner", "ax": ax, "sector": 0, "n": n,
                             "vol": n * 1.0, "bone_n": n * (1 - por), "pore_n": n * por, "pore_dn": n * por, "pd_sum": n * por * 100.0,
                             "bt_sum": n * (1 - por) * 50.0, "bt_n": n * (1 - por), "net_len": n * 0.01, "junctions": n * 0.001})
    R = pd.DataFrame(rows)
    cov = ST.coverage(R)
    assert set(cov[cov.specimen.str.startswith("a")].complete_slices) == {12} and set(cov[cov.specimen.str.startswith("b")].complete_slices) == {20}
    vals, cov, common = ST.standard_region(R, "condition")
    assert common == {"tibia": 12}
    whole = R.groupby(["specimen", "condition"])[["pore_n", "n"]].sum().assign(p=lambda d: d.pore_n / d.n).groupby("condition").p.mean()
    assert whole["b"] - whole["a"] > 0.05                                         # an artefact of the scanned length
    std = vals.groupby("condition").porosity.mean()
    assert abs(std["b"] - std["a"]) < 0.01
    t = ST.specimen_tests(vals, "condition", "a", "b", metrics=ST.STANDARD)
    assert (~t[t.metric == "porosity"].verdict.str.startswith("different")).all()


def test_snow_grid_is_fixed_and_mixed_grids_are_not_compared():
    """SNOW2 results depend on the grid: a fixed `snow_downsample` gives every
    bone the same grid, and a study drops the SNOW2 descriptors if the grids differ."""
    from scipy import ndimage as ndi
    from bonecanalnet import network as NW
    from bonecanalnet.config import Config
    rng = np.random.default_rng(0)
    canal = ndi.gaussian_filter(rng.standard_normal((48, 48, 48)), 2.5) > 0
    roi = S.BoneROI(1, "tibia", (slice(0, 48),) * 3, 1000, [])
    m1 = NW.snow_network(canal, roi, Config(snow_downsample=1, snow_max_voxels=1e3))[0]      # the size limit does not apply
    m2 = NW.snow_network(canal, roi, Config(snow_downsample=2))[0]
    auto = NW.snow_network(canal, roi, Config(snow_max_voxels=2e4))[0]
    assert m1["snow_downsample"] == 1 and m2["snow_downsample"] == 2 and auto["snow_downsample"] == 2
    assert m1["snow_N.pores"] > m2["snow_N.pores"]                # the grid changes the result
    s = pd.DataFrame({"specimen": ["a", "a", "b", "b"], "bone": ["femur", "tibia", "femur", "tibia"], "snow_downsample": [2, 2, 3, 2],
                      "snow_coordination_mean": [6.0, 6.1, 7.0, 6.2], "BV/TV": [0.4, 0.4, 0.4, 0.4]})
    out, factors = ST.same_snow_grid(s)
    assert factors == [2, 3] and out.snow_coordination_mean.isna().all() and out["BV/TV"].notna().all()
    s["snow_downsample"] = 2
    out, factors = ST.same_snow_grid(s)
    assert factors == [2] and out.snow_coordination_mean.notna().all()
