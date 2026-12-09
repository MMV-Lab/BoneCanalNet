"""Joint tunnels (tunnels.py): channels that enter a bone through its surface at the joint.
Checked on profiles with known ends and on a bone whose wall is pierced by channels of known width and length."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import tifffile

from bonecanalnet import tunnels as T
from bonecanalnet.config import Config
from bonecanalnet.phantom import make_tunnel_phantom

REGION = 120            # voxels from the joint end


# ------------------------------------------------------------------ the rule that ends an entry
def test_entry_ends_where_a_channel_opens_into_a_wider_space():
    funnel = [80, 55]                                       # the opening is wider than the channel
    channel = [30] * 12
    marrow = [45, 70, 110, 160, 230, 300, 380]
    e = T.entry_end(np.array(funnel + channel + marrow, float), end_factor=2.0, widening_factor=4.0)
    assert e["kind"] == "through"
    assert e["a_throat"] == 30 and 2 <= e["k_throat"] <= 13
    assert e["k_end"] == 14                                 # the last shell at most twice the throat (45), not the first one beyond it
    assert e["k_widen"] == 17                               # 160 >= 4 x 30 on two shells in a row
    # a stricter end: 1.4 x the throat
    assert T.entry_end(np.array(funnel + channel + marrow, float), end_factor=1.4)["k_end"] == 13


def test_entry_that_ends_in_bone_or_never_widens_is_not_a_tunnel():
    assert T.entry_end(np.array([60, 30, 30, 30, 28, 20, 9, 0, 0, 0], float))["kind"] == "blind"
    assert T.entry_end(np.array([60, 30, 30, 30, 28, 20, 9, 0, 0, 0], float))["k_end"] == 6
    steady = np.array([40] + [30] * 30, float)
    assert T.entry_end(steady, complete=False)["kind"] == "undecided"       # look further before deciding
    assert T.entry_end(steady, complete=True)["kind"] == "continues"
    # a ragged thread at the limit of resolution: jumps between 1 and 6 voxels are not "widening"
    thread = np.array([20, 2, 5, 1, 6, 2, 5, 1, 6, 3, 5, 2, 6, 2, 5, 2] * 2, float)
    assert T.entry_end(thread, floor_area=7.0, complete=True)["kind"] == "continues"
    # one ragged shell does not end a channel
    spike = np.array([50] + [30] * 6 + [130] + [30] * 6 + [60, 130, 200, 300], float)
    e = T.entry_end(spike)
    assert e["kind"] == "through" and e["k_end"] >= 13


def test_cross_section_and_depth_of_a_straight_channel():
    pore = np.zeros((60, 31, 31), bool)
    y, x = np.ogrid[:31, :31]
    disc = (y - 15) ** 2 + (x - 15) ** 2 <= 5.0 ** 2
    pore[5:55] = disc
    seeds = np.argwhere(pore[5:6]) + [5, 0, 0]
    g, lo, A = T.front_profile(pore, seeds, 40)
    assert np.allclose(A[:40], disc.sum())                  # every shell is one cross-section
    assert g[45 - lo[0], 15 - lo[1], 15 - lo[2]] == pytest.approx(40.0)     # 40 voxels below the opening
    assert np.isinf(g[10 - lo[0], 2 - lo[1], 2 - lo[2]])    # bone is not entered
    # a channel that runs diagonally: its length through the pore space within 10 % of the true one
    pore = np.zeros((70, 70, 21), bool)
    for k in range(60):
        pore[5 + k, 5 + k, 8:13] = True
        pore[5 + k, 6 + k, 8:13] = True
    g, lo, A = T.front_profile(pore, np.argwhere(pore[5:6]) + [5, 0, 0], 100)
    far = np.argwhere(np.isfinite(g))
    reach = g[np.isfinite(g)].max()
    assert reach == pytest.approx(59 * np.sqrt(2), rel=0.10)


def test_settings_must_define_the_joint_region():
    cfg = Config()
    with pytest.raises(ValueError, match="tunnel_region_length"):
        T.settings_from(cfg)
    s = T.settings_from(Config(voxel_size=5.0, unit="um", closing_radius=150, tunnel_region_length={"femur": 1200, "tibia": 600}))
    assert s["region_length"] == {"femur": 240.0, "tibia": 120.0} and s["max_length"] == 120.0      # voxels; 4 x the closing radius
    with pytest.raises(ValueError, match="widening"):
        T.settings_from(cfg, region_length=100, end_factor=3.0, widening_factor=2.0)


# ------------------------------------------------------------------ a bone with channels of known size
def _analyse(folder, vol):
    from bonecanalnet.pipeline import run
    tifffile.imwrite(folder / "bone.tif", vol)
    cfg = dict(n_bones=1, bone_names=["bone"], closing_radius="10vox", macro_threshold="none", snow=False, n_bootstrap=10, make_3d=False)
    out = folder / "out"
    run(folder / "bone.tif", out, Config(joint_end="start", **cfg))
    sf = np.load(out / "network" / "bone_surface_regions.npz")
    if sf["joint_distance"][sf["verts"][:, 0] < 60].mean() > 100:           # the long axis points the other way: the joint end is its other end
        import shutil
        shutil.rmtree(out)
        run(folder / "bone.tif", out, Config(joint_end="end", **cfg))
    return out


@pytest.fixture(scope="module")
def phantom(tmp_path_factory):
    d = tmp_path_factory.mktemp("tunnels")
    vol, truth = make_tunnel_phantom()
    out = _analyse(d, vol)
    before = {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in list((out / "tables").glob("*.csv")) + [out / "summary.csv", out / "run.json"]}
    marked = np.zeros(vol.shape, np.uint8)
    t0 = [t for t in truth if t["name"].startswith("straight, 10")][0]
    z, y, x = np.ogrid[:vol.shape[0], :vol.shape[1], :vol.shape[2]]
    c = np.array([t0["z"], t0["y"], t0["x"]]) - 8 * np.array([0, 0, 1.0])     # a blob drawn by hand: around the channel, 8 voxels into the wall
    marked[(z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 <= 9 ** 2] = 1
    marked[(z - 150) ** 2 + (y - 75) ** 2 + (x - (75 - 48)) ** 2 <= 4 ** 2] = 2          # a mark inside solid bone
    tifffile.imwrite(d / "marked.tif", marked, compression="zlib")
    res = T.analyse_specimen(out, marked=d / "marked.tif", region_length=REGION)
    return {"out": out, "truth": truth, "res": res, "vol": vol, "before": before, "dir": d}


def _match(table, tr):
    d = np.linalg.norm(table[["z", "y", "x"]].to_numpy(float) - [tr["z"], tr["y"], tr["x"]], axis=1)
    j = int(np.argmin(d))
    return table.iloc[j] if d[j] < 12 else None


def test_known_tunnels_are_found_and_measured(phantom):
    t = phantom["res"]["table"]
    for tr in [x for x in phantom["truth"] if x["kind"] == "tunnel"]:
        r = _match(t, tr)
        assert r is not None and r.selected and r["shape"] == "tunnel", tr["name"]
        assert r.throat_diameter == pytest.approx(tr["diameter"], abs=1.0), tr["name"]                 # within a voxel
        assert r.pore_diameter_local_thickness == pytest.approx(tr["diameter"], abs=1.0), tr["name"]   # the main analysis agrees
        tol = 2.0 if "oblique" not in tr["name"] else 0.2 * tr["length"]
        assert r.length == pytest.approx(tr["length"], abs=tol), tr["name"]
        assert r.centreline_length > 0.6 * tr["length"] and r.centreline_branches >= 1                   # the centre-line runs through it
    ob = _match(t, [x for x in phantom["truth"] if "oblique" in x["name"]][0])
    st = _match(t, [x for x in phantom["truth"] if x["name"].startswith("straight, 6")][0])
    assert ob.angle_to_surface_normal == pytest.approx(40, abs=8) and st.angle_to_surface_normal < 8
    assert int(t.selected.sum()) == 5                                                                     # and nothing else is counted as a tunnel


def test_what_is_not_a_joint_tunnel_is_not_counted(phantom):
    t, truth = phantom["res"]["table"], {x["kind"]: x for x in phantom["truth"]}
    w = _match(t, truth["window"])
    assert w is not None and w.window and not w.selected and w["shape"] == "window" and w.aspect < 1
    assert w.throat_diameter == pytest.approx(12, abs=2.0)
    d = _match(t, truth["dimple"])
    assert d is None or (d.kind == "blind" and d["shape"] == "pit" and not d.blind_tunnel and not d.selected)   # wider than deep: a pit, not a tunnel
    g = _match(t, truth["groove"])
    assert g is None or (g.kind != "through" and not g.selected and not g.window)                         # a groove under the envelope leads nowhere
    n = _match(t, truth["narrow"])
    assert n is None or not (n.selected or n.window)                                                      # below the resolution: never counted
    o = _match(t, truth["outside"])
    assert o is not None and o.kind == "through" and not o.in_joint_region and not o.selected and "outside" in o.reason
    assert int(t.window.sum()) == 1


def test_blind_tunnels_are_found_measured_and_counted_separately(phantom):
    """Channels that enter at the joint and end in bone: found, with their width (median along the entry) and depth, and never mixed with the tunnels."""
    t = phantom["res"]["table"]
    blind = [x for x in phantom["truth"] if x["kind"] == "blind tunnel"]
    assert len(blind) == 2
    for tr in blind:
        r = _match(t, tr)
        assert r is not None and r.kind == "blind" and r.blind_tunnel and not r.selected and not r.window, tr["name"]
        assert r.median_diameter == pytest.approx(tr["diameter"], abs=1.0), tr["name"]
        assert r.length == pytest.approx(tr["length"], abs=2.0), tr["name"]
        assert r.throat_diameter < r.median_diameter                      # the narrowest cross-section of a blind entry is its tip
    s = phantom["res"]["summary"].set_index("bone")
    assert int(t.blind_tunnel.sum()) == 2 and s.loc["bone", "n_blind_tunnels"] == 2 and s.loc["bone", "n_tunnels"] == 5 and s.loc["all", "n_tunnels_all"] == 7
    with tifffile.TiffFile(phantom["out"] / T.FOLDER / "blind_tunnel_labels.tif") as f:
        lab = f.asarray()
    with tifffile.TiffFile(phantom["out"] / T.FOLDER / "tunnel_labels.tif") as f:
        tun = f.asarray()
    assert set(np.unique(lab)) - {0} == set(t.tunnel[t.blind_tunnel]) and not ((lab > 0) & (tun > 0)).any()
    assert not phantom["vol"][lab > 0].any()                              # only pore space
    # switched off: the tunnels stay exactly as they are, and nothing blind is counted or written
    off = T.analyse_specimen(phantom["out"], out=phantom["dir"] / "no_blind", figures=False, marked=False, region_length=REGION, include_blind=False)
    assert int(off["table"].blind_tunnel.sum()) == 0 and not (phantom["dir"] / "no_blind" / "blind_tunnel_labels.tif").exists()
    cols = ["tunnel", "selected", "window", "throat_diameter", "length"]
    pd.testing.assert_frame_equal(off["table"][cols], t[cols])


def test_summary_and_surface_area(phantom):
    s = phantom["res"]["summary"].set_index("bone")
    assert s.loc["bone", "n_tunnels"] == 5 and s.loc["bone", "n_windows"] == 1 and s.loc["all", "n_perforations"] == 6
    R = 55.0
    area = 2 * np.pi * R ** 2 + 2 * np.pi * R * (REGION - R)                    # half sphere and the stretch of shaft within the region
    assert s.loc["bone", "region_area"] == pytest.approx(area, rel=0.03)
    assert s.loc["bone", "tunnels_per_area"] == pytest.approx(5 / s.loc["bone", "region_area"])
    assert s.loc["bone", "n_tunnels_region_plus_20pct"] == 6                    # the tunnel just beyond the region
    assert s.loc["bone", "n_tunnels_region_minus_20pct"] <= 5
    assert s.loc["bone", "n_tunnels_aspect_minus_25pct"] >= 5 >= s.loc["bone", "n_tunnels_aspect_plus_25pct"]


def test_label_volumes_hold_the_entries_and_only_pore_space(phantom):
    out, res = phantom["out"] / T.FOLDER, phantom["res"]
    lab = tifffile.imread(out / "tunnel_labels.tif")
    win = tifffile.imread(out / "window_labels.tif")
    t = res["table"]
    assert lab.shape == phantom["vol"].shape and win.shape == lab.shape
    assert set(np.unique(lab)) - {0} == set(t[t.selected].tunnel) and set(np.unique(win)) - {0} == set(t[t.window].tunnel)
    assert not phantom["vol"][lab > 0].any() and not phantom["vol"][win > 0].any()          # no bone voxel in an entry
    comp = tifffile.imread(phantom["out"] / "labels" / "bone_compartments.tif")
    bb = np.array(res["specimen"]["bones"][0]["bbox"])
    sub = lab[bb[0, 0]:bb[0, 1], bb[1, 0]:bb[1, 1], bb[2, 0]:bb[2, 1]]
    assert (comp[sub > 0] == 3).all()                                                       # every labelled voxel is pore network of the main analysis
    for r in t[t.selected].itertuples():
        assert (lab == r.tunnel).sum() == pytest.approx(r.volume, rel=1e-6)                 # voxel size 1: volume = number of voxels
    cl = pd.read_csv(out / "tunnel_centreline.csv")
    assert set(cl.tunnel) <= set(t[t.selected].tunnel) and len(cl) > 20
    zyx = np.rint(cl[["z", "y", "x"]].to_numpy()).astype(int)
    assert (lab[zyx[:, 0], zyx[:, 1], zyx[:, 2]] == cl.tunnel.to_numpy()).all()             # each centre-line point lies in its tunnel


def test_the_main_analysis_is_not_touched(phantom):
    out = phantom["out"]
    after = {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in list((out / "tables").glob("*.csv")) + [out / "summary.csv", out / "run.json"]}
    assert after == phantom["before"]
    for f in ("tunnels.csv", "tunnel_summary.csv", "tunnel_labels.tif", "tunnels_3d.html", "tunnel_report.html", "tunnels.json", "figures/tunnel_map.png", "figures/tunnel_sections.png"):
        assert (out / T.FOLDER / f).exists(), f
    info = json.loads((out / T.FOLDER / "tunnels.json").read_text())
    assert info["n_tunnels"] == 5 and info["settings"]["region_length"] == {"default": float(REGION)}


def test_tunnels_marked_by_hand_are_compared_with_what_is_found(phantom):
    m = phantom["res"]["marked"]["table"].set_index("marked")
    t = phantom["res"]["table"]
    hit = t[t.tunnel == m.loc[1, "found_tunnel"]].iloc[0]
    assert hit.selected and m.loc[1, "found_is_joint_tunnel"] and hit.throat_diameter == pytest.approx(10, abs=1)
    assert m.loc[1, "found_inside_marked"] > 0.6 and 0.1 < m.loc[1, "marked_inside_found"] < 0.9 and m.loc[1, "share_bone"] > 0.2     # the blob is cruder than the entry
    assert m.loc[2, "found_tunnel"] == 0 and m.loc[2, "share_bone"] == pytest.approx(1.0) and m.loc[2, "dice"] == 0
    assert (phantom["out"] / T.FOLDER / "figures" / "marked_1_sections.png").exists()


def test_study_of_two_conditions(phantom, tmp_path):
    """Two bones without and two with four more tunnels: the study table, the comparison and its report; finished specimens are kept."""
    rows = [{"specimen": "a1", "condition": "few", "output_dir": str(phantom["out"]), "status": "ok"}]
    for name, cond, seed, extra in (("a2", "few", 1, 0), ("b1", "more", 2, 4), ("b2", "more", 3, 4)):
        d = tmp_path / name
        d.mkdir()
        vol, _ = make_tunnel_phantom(seed=seed, extra=extra)
        rows.append({"specimen": name, "condition": cond, "output_dir": str(_analyse(d, vol)), "status": "ok"})
    study = tmp_path / "study"
    study.mkdir()
    pd.DataFrame(rows).to_csv(study / "manifest_analysed.csv", index=False)
    r = T.run_study(study, group="condition", ref="few", region_length=REGION)
    S = r["summary"]
    n = S[S.bone == "all"].set_index("specimen").n_tunnels
    assert list(n[["a1", "a2"]]) == [5, 5] and list(n[["b1", "b2"]]) == [9, 9]
    tests = r["tests"].set_index(["bone", "metric"])
    assert tests.loc[("all", "n_tunnels"), "diff_pct"] == pytest.approx(80.0)
    assert tests.loc[("all", "n_tunnels"), "p"] >= 1 / 3 - 1e-9                 # two against two: no test can be significant, and none is claimed
    assert not tests.verdict.str.startswith("different").any()
    page = (study / T.FOLDER / "tunnel_comparison.html").read_text(encoding="utf-8")
    assert "no permutation test can give p below" in page and "5.0 joint tunnels per specimen in few and 9.0 in more" in page
    assert (study / T.FOLDER / "all_tunnels.csv").exists() and (study / T.FOLDER / "specimen_summary.csv").exists()
    # where the tunnels are: bands along the bone (the four extra tunnels lie 60 to 120 voxels from the joint end), one report per condition, 3D maps
    pos = r["positions"]
    ax_ = pos[(pos.kind == "tunnel") & (pos.level == "axial")].set_index("from")
    assert list(ax_.mean_few) == [2.0, 0.0, 3.0, 0.0] and list(ax_.mean_more) == [2.0, 0.0, 6.0, 1.0] and list(ax_["diff"]) == [0.0, 0.0, 3.0, 1.0]
    assert (ax_.p_fwe >= ax_.p_min - 1e-9).all() and not (pos.p_fwe_all < 0.05).any()        # two against two: nothing can be significant
    assert set(pos.level) == {"axial"}                                                      # the sides of this bone are not anatomical: sectors are not compared
    for lv in ("few", "more"):
        d = study / T.FOLDER / f"condition_{lv}"
        page = (d / "tunnel_condition_report.html").read_text(encoding="utf-8")
        assert f"Joint tunnels of condition “{lv}”" in page and "joint tunnels per specimen" in page and (d / "tunnel_map_3d.html").exists()
        assert (d / "tunnel_condition_summary.csv").exists() and "tunnel_report.html" in page
    assert (study / T.FOLDER / "tunnel_difference_map_3d.html").exists() and (study / T.FOLDER / "tunnel_position_tests.csv").exists()
    assert "Where the tunnels are" in page_ if (page_ := (study / T.FOLDER / "tunnel_comparison.html").read_text(encoding="utf-8")) else False
    assert "condition_few/tunnel_condition_report.html" in page_ and "tunnel_difference_map_3d.html" in page_
    assert not list(study.rglob("METHODS.*")) and "/docs/METHODS.html#sec-9" in page_          # one copy of the methods, in the repository; the reports link to it
    # a second call keeps the specimens; other settings repeat them
    stamp = {x["specimen"]: (pd.Timestamp.now(), (tmp_path / x["specimen"] / "out" / T.FOLDER / "tunnels.json").stat().st_mtime_ns) for x in rows[1:]}
    T.run_study(study, group="condition", ref="few", region_length=REGION)
    assert all((tmp_path / k / "out" / T.FOLDER / "tunnels.json").stat().st_mtime_ns == v[1] for k, v in stamp.items())
    r2 = T.run_study(study, group="condition", ref="few", region_length=REGION, min_aspect=3.0)
    assert all((tmp_path / k / "out" / T.FOLDER / "tunnels.json").stat().st_mtime_ns != v[1] for k, v in stamp.items())
    assert r2["summary"].n_tunnels.sum() < S.n_tunnels.sum()                    # a stricter definition of "tunnel": fewer of them, more windows


def test_marked_comparison_is_kept_when_the_specimen_is_analysed_again(phantom):
    """A later run without `marked` (as a study does) repeats the comparison; once the marked volume is gone, no stale comparison stays."""
    folder = phantom["out"] / T.FOLDER
    res = T.analyse_specimen(phantom["out"], region_length=REGION, end_factor=2.5)
    assert res["marked"] is not None and list(res["marked"]["table"].found_tunnel > 0) == [True, False]
    assert (folder / "marked_tunnels.csv").exists() and "Tunnels marked by hand" in (folder / "tunnel_report.html").read_text(encoding="utf-8")
    (phantom["dir"] / "marked.tif").unlink()
    res = T.analyse_specimen(phantom["out"], region_length=REGION)
    assert res["marked"] is None and not (folder / "marked_tunnels.csv").exists() and not list((folder / "figures").glob("marked_*"))
    assert "Tunnels marked by hand" not in (folder / "tunnel_report.html").read_text(encoding="utf-8")


def test_tunnels_only_mode_gives_the_same_tunnels_without_the_network(phantom, tmp_path):
    """`analysis: tunnels` leaves out morphometry, centre-line, network and regional maps; the tunnels are the same."""
    from bonecanalnet.pipeline import run
    c = Config.from_dict(json.loads((phantom["out"] / "run.json").read_text(encoding="utf-8"))["config"])
    c.analysis, c.tunnel_region_length = "tunnels", REGION
    out = tmp_path / "only"
    run(phantom["dir"] / "bone.tif", out, c)
    a, b = phantom["res"]["table"].reset_index(drop=True), pd.read_csv(out / T.FOLDER / "tunnels.csv")
    net = ["centreline_length", "centreline_branches", "pore_diameter_local_thickness", "branches", "reason", "other_openings"]
    same = [k for k in a.columns if k not in net]
    pd.testing.assert_frame_equal(a[same], b[same], check_dtype=False)
    assert b.centreline_length.isna().all()                                   # no centre-line was computed, and none is claimed
    for name in ("tunnel_labels.tif", "window_labels.tif", "blind_tunnel_labels.tif"):
        assert (tifffile.imread(out / T.FOLDER / name) == tifffile.imread(phantom["out"] / T.FOLDER / name)).all(), name
    assert not (out / "tables" / "branches.csv").exists() and not (out / "report.html").exists() and not (out / T.FOLDER / "tunnel_centreline.csv").exists()
    assert not list((out / "network").glob("*_skeleton_points.npz")) and (out / T.FOLDER / "tunnel_report.html").exists()
    stages = [r["stage"] for r in json.loads((out / "run.json").read_text(encoding="utf-8"))["timing"]]
    assert "joint tunnels" in stages and "morphometry" not in stages and "mouths + thinning" not in stages
    with pytest.raises(ValueError, match="holds a full analysis"):            # a full analysis is never overwritten by the short one
        run(phantom["dir"] / "bone.tif", phantom["out"], c)
    c.tunnel_region_length = None
    with pytest.raises(ValueError, match="tunnel_region_length"):             # stops before any computing
        run(phantom["dir"] / "bone.tif", tmp_path / "none", c)


def test_whole_analysis_on_the_joint_tunnels_only(phantom, tmp_path):
    """`analysis: joint_tunnels`: the same analysis and reports, with the tunnel entries as the only pore space and network."""
    from bonecanalnet.pipeline import run
    c = Config.from_dict(json.loads((phantom["out"] / "run.json").read_text(encoding="utf-8"))["config"])
    c.analysis, c.tunnel_region_length, c.make_report = "joint_tunnels", REGION, True
    out = tmp_path / "joint"
    s = run(phantom["dir"] / "bone.tif", out, c).set_index("bone")
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    # the tunnels are the same as after the analysis of the whole network
    a, b = phantom["res"]["table"].reset_index(drop=True), pd.read_csv(out / T.FOLDER / "tunnels.csv")
    net = ["centreline_length", "centreline_branches", "pore_diameter_local_thickness", "branches", "reason", "other_openings"]
    pd.testing.assert_frame_equal(a[[k for k in a.columns if k not in net]], b[[k for k in a.columns if k not in net]], check_dtype=False)
    # the pore space of the analysis is exactly the entries of the tunnels and of the blind tunnels; everything else is the cavity behind them
    comp = tifffile.imread(out / "labels" / "bone_compartments_joint_tunnels.tif")
    whole = tifffile.imread(out / "labels" / "bone_compartments_whole_pore_space.tif")
    bb = np.array(meta["qc"][0]["bbox"])
    crop = lambda v: v[bb[0, 0]:bb[0, 1], bb[1, 0]:bb[1, 1], bb[2, 0]:bb[2, 1]]
    ent = crop(tifffile.imread(out / T.FOLDER / "tunnel_labels.tif")) > 0
    ent |= crop(tifffile.imread(out / T.FOLDER / "blind_tunnel_labels.tif")) > 0
    assert ((comp == 3) == ent).all() and ((whole == 3) & ~ent == (comp == 2)).all() and ((comp == 1) == (whole == 1)).all()
    assert not (crop(tifffile.imread(out / T.FOLDER / "window_labels.tif")) > 0)[comp == 3].any()          # the window is not part of it
    assert s.loc["bone", "Po.V"] == ent.sum() == meta["qc"][0]["joint_tunnels"]["entry_voxels"]
    # its network: one mouth at the surface per tunnel and blind tunnel, one at the inner end per tunnel, one path through the wall per tunnel
    assert s.loc["bone", "N.mouths_periosteal"] == 7 and s.loc["bone", "N.mouths_endosteal"] == 5 and s.loc["bone", "N.transcortical_paths"] == 5
    br = pd.read_csv(out / "tables" / "branches.csv")
    assert 7 <= len(br) <= 12 and s.loc["bone", "Po.Le_total"] == pytest.approx(br.length.sum())
    # the diameters come from the entries alone: within a voxel of the truth, for every tunnel
    for tr in [x for x in phantom["truth"] if x["kind"] == "tunnel"]:
        r = _match(b, tr)
        assert r.pore_diameter_local_thickness == pytest.approx(tr["diameter"], abs=1.0) and r.centreline_length > 0.6 * tr["length"], tr["name"]
    # the bone itself is measured as before, the reports say what they describe, and the two analyses never share a folder
    full = pd.read_csv(phantom["out"] / "summary.csv").set_index("bone")
    assert s.loc["bone", "BV"] == full.loc["bone", "BV"] and s.loc["bone", "Po.V"] < 0.01 * full.loc["bone", "Po.V"]
    assert "Joint tunnels only" in (out / "report.html").read_text(encoding="utf-8") and (out / T.FOLDER / "tunnel_report.html").exists()
    with pytest.raises(ValueError, match="would overwrite"):
        run(phantom["dir"] / "bone.tif", phantom["out"], c)
    c.analysis = "full"
    with pytest.raises(ValueError, match="would overwrite"):
        run(phantom["dir"] / "bone.tif", out, c)


def test_position_test_keeps_its_error_rate_and_finds_a_real_difference():
    """Numbers of tunnels per cell: without a difference at most about 5 % of studies show a significant cell; a cell with two more tunnels per specimen is found."""
    from bonecanalnet.tunnelstudy import cell_tests
    rng = np.random.default_rng(11)
    lab = np.r_[np.zeros(10, bool), np.ones(10, bool)]
    false = sum((cell_tests(rng.poisson(0.4, (20, 32)), lab, n_perm=1000, seed=i)[2] < 0.05).any() for i in range(200))
    assert false <= 20                                                                      # nominal 10 of 200
    hits = 0
    for i in range(60):
        X = rng.poisson(0.4, (20, 32)).astype(float)
        X[lab, 5] += rng.poisson(3.0, 10)
        d, p, pf, n, pmin = cell_tests(X, lab, n_perm=1000, seed=i)
        hits += bool(pf[5] < 0.05 and d[5] > 0)
    assert hits >= 54
    d, p, pf, n, pmin = cell_tests(np.array([[1, 0], [1, 0], [3, 0], [3, 0]], float), np.array([False, False, True, True]))
    assert n == 6 and pmin == pytest.approx(1 / 3) and d[0] == pytest.approx(2) and p[0] == pytest.approx(1 / 3) and pf[1] == 1.0   # exact enumeration; an empty cell is never "different"


def test_zoomed_views_keep_the_proportions():
    """A zoom of the 3D scene gives the scene box the proportions of the zoomed ranges (otherwise the part is drawn stretched)."""
    v = T.zoom_view([0, 0, 0], [100, 400, 200])
    r = v["scene.aspectratio"]
    ext = {"x": v["scene.xaxis.range"][1] - v["scene.xaxis.range"][0], "y": v["scene.yaxis.range"][1] - v["scene.yaxis.range"][0], "z": v["scene.zaxis.range"][1] - v["scene.zaxis.range"][0]}
    assert v["scene.aspectmode"] == "manual" and r["x"] / ext["x"] == pytest.approx(r["y"] / ext["y"]) == pytest.approx(r["z"] / ext["z"])
    assert T.WHOLE_VIEW["scene.aspectmode"] == "data"
