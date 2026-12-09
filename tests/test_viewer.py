"""The 3D viewer must show the network as it is: a connected component is one
connected object on the screen, at any point budget."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.sparse import csgraph

from bonecanalnet import viz3d as V
from bonecanalnet.config import Config


def pieces(polylines):
    """Number of connected pieces of a set of polylines; two polylines are connected if they share an end point."""
    ends = np.array([q for pl in polylines for q in (pl[0], pl[-1])]).round(4)
    _, key = np.unique(ends, axis=0, return_inverse=True)
    key = np.asarray(key).ravel()
    n = len(polylines)
    owner = np.repeat(np.arange(n), 2)
    g = sparse.coo_matrix((np.ones(2 * n), (owner, n + key)), shape=(n + key.max() + 1,) * 2)
    return len(np.unique(csgraph.connected_components(g, directed=False)[1][:n]))


def trace_lines(trace):
    """Polylines of a plotly line trace (separated by NaN)."""
    pts = np.c_[np.asarray(trace.x, float), np.asarray(trace.y, float), np.asarray(trace.z, float)]
    cut = np.flatnonzero(np.isnan(pts[:, 0]))
    return [pts[a:b] for a, b in zip(np.r_[0, cut[:-1] + 1], cut) if b > a]


def toy():
    """Two branches joined by a junction link, and a separate small branch.
    A -- link -- B   (component 0)         C   (component 1)"""
    def line(a, b, n):
        return np.linspace(a, b, n).astype(np.float32)
    paths = [line((0, 0, 0), (0, 0, 10), 11), line((0, 0, 10), (0, 0, 12), 3), line((0, 0, 12), (0, 8, 20), 9), line((30, 30, 30), (30, 30, 34), 5)]
    kept = np.array([True, False, True, True])
    n = [len(q) for q in paths]
    p = {"coords": np.vstack(paths), "indptr": np.r_[0, np.cumsum(n)], "kept": kept, "path": np.repeat(np.arange(4), n).astype(np.int32),
         "radius": np.full(sum(n), 1.5, np.float32), "dl": np.ones(sum(n), np.float32), "radial_pos": np.full(sum(n), 0.5, np.float32),
         "phi": np.zeros(sum(n), np.float32), "cls": np.array(["longitudinal"] * sum(n))}
    br = pd.DataFrame({"bone": "b", "branch": [0, 1, 2], "network_component": [0, 0, 1], "length": [10.0, 11.0, 4.0], "orientation": "longitudinal",
                       "tortuosity": 1.0, "phi": 0.0, "theta": 0.0})
    nd = pd.DataFrame({"kind": [], "z": [], "y": [], "x": [], "degree": []})
    return p, br, nd


def test_a_junction_link_belongs_to_the_component_it_connects():
    p, br, _ = toy()
    sets, comp = V.path_components(p, br)
    assert sets[0] == sets[1] == sets[2] != sets[3]
    assert list(comp) == [0, 0, 0, 1]


def test_a_component_is_never_drawn_in_part():
    p, br, _ = toy()
    sets, _ = V.path_components(p, br)
    full, ids, info = V._polylines(p, 10_000, sets)
    assert len(full) == 4 and info["stride"] == 1 and all(len(ii) == n for ii, n in zip(full, np.diff(p["indptr"])))
    for budget in (24, 16, 12, 5, 1):
        idx, ids, info = V._polylines(p, budget, sets)
        assert {0, 1, 2} <= set(ids)                                         # the largest component is complete at any budget
        for ii, pth in zip(idx, ids):                                        # both ends of every path are drawn: paths still meet
            assert ii[0] == p["indptr"][pth] and ii[-1] == p["indptr"][pth + 1] - 1
        assert pieces([p["coords"][ii] for ii, pth in zip(idx, ids) if pth < 3]) == 1
        if 3 not in ids:                                                     # the small component is left out whole, and this is reported
            assert info["sets_left_out"] == 1 and info["length_left_out"] == pytest.approx(5 / 28)
    info = V._polylines(p, 16, sets)[2]                                      # fewer points along the paths come first ...
    assert info["stride"] > 1 and not info["straight"] and info["sets_left_out"] == 0
    info = V._polylines(p, 12, sets)[2]                                      # ... then straight lines between the ends ...
    assert info["straight"] and info["sets_left_out"] == 0 and info["n_drawn"] == 4
    assert V._polylines(p, 11, sets)[2]["sets_left_out"] == 1                # ... and only then a whole small component is left out


def test_every_view_of_the_scene_holds_the_whole_centre_line():
    p, br, nd = toy()
    r = {"roi": V._Bone("b"), "points": p, "branches": br, "nodes": nd, "meshes": []}
    fig, notes = V.build_scene([r], Config(scene_max_points=400_000))
    assert not notes
    link = p["coords"][11:14][:, [0, 2, 1]]                                  # the scene shows (z, x, y)
    by_name = {t.name: t for t in fig.data}
    for name in ("b: pore network", "b: depth", "b: component #1", "links inside junctions"):
        got = np.vstack(trace_lines(by_name[name]))
        assert all((np.abs(got - q).sum(1) < 1e-4).any() for q in link), name
    assert pieces(trace_lines(by_name["b: component #1"])) == 1 and len(trace_lines(by_name["b: component #1"])) == 3
    assert len(trace_lines(by_name["b: component #2"])) == 1
    # orientation view: the link is grey, not coloured as if it had a direction
    assert not any((np.abs(np.vstack(trace_lines(by_name["longitudinal"])) - link[1]).sum(1) < 1e-4))


@pytest.fixture(scope="module")
def foam_run(tmp_path_factory):
    """A tube of bone with struts across a wide cavity: wide junctions, hence many junction links."""
    import tifffile
    from bonecanalnet.pipeline import run
    d = tmp_path_factory.mktemp("foam")
    rng = np.random.default_rng(3)
    z, y, x = np.ogrid[:150, :96, :96]
    rr = np.hypot(y - 48, x - 48)
    vol = ((rr <= 42) & (rr >= 36)) | ((rr <= 42) & ((z < 6) | (z >= 144)))
    for _ in range(40):                                                       # struts across the cavity
        zc, ang, w = rng.uniform(12, 138), rng.uniform(0, np.pi), rng.uniform(2.0, 3.5)
        dist = np.abs((y - 48) * np.cos(ang) - (x - 48) * np.sin(ang))
        vol |= (rr <= 42) & (dist <= w) & (np.abs(z - zc - 0.25 * ((y - 48) * np.sin(ang) + (x - 48) * np.cos(ang))) <= w)
    tifffile.imwrite(d / "foam.tif", vol.astype(np.uint8))
    run(d / "foam.tif", d / "out", Config(n_bones=1, bone_names=["bone"], closing_radius="6vox", macro_threshold="none", snow=False,
                                          n_bootstrap=10, make_3d=True, scene_max_points=400_000))
    return d / "out"


def test_scene_of_an_analysed_bone_shows_connected_components_as_connected(foam_run):
    assert (foam_run / "network_3d.html").exists()
    results, cfg = V.load_results(foam_run)
    r = results[0]
    p, br = r["points"], r["branches"]
    kept = np.asarray(p["kept"], bool)
    assert (~kept).sum() > 10, "the test needs junction links"
    big = br.groupby("network_component").length.sum().idxmax()
    branch_ids = np.flatnonzero(kept)[(br.network_component == big).values]
    only_branches = [p["coords"][p["indptr"][i]:p["indptr"][i + 1]] for i in branch_ids]
    assert pieces(only_branches) > 1                                          # what the viewer drew before: the component falls apart
    fig, notes = V.build_scene(results, cfg)
    comp1 = [t for t in fig.data if t.name == "bone: component #1"][0]
    assert pieces(trace_lines(comp1)) == 1 and len(trace_lines(comp1)) > len(branch_ids) and not notes
    # the same with fewer and fewer points to draw
    sets, comp = V.path_components(p, br)
    assert (comp[np.flatnonzero(kept)] == br.network_component.values).all()
    for budget in (5_000, 1_500, 300):
        idx, ids, info = V._polylines(p, budget, sets)
        drawn = [p["coords"][ii] for ii, pth in zip(idx, ids) if comp[pth] == big]
        assert pieces(drawn) == 1 and len(drawn) == (comp == big).sum(), budget
    assert info["straight"] and info["sets_left_out"] >= 0


def test_views_are_rebuilt_from_the_tables_and_vtk_holds_all_paths(foam_run):
    import pyvista as pv
    before = (foam_run / "network_3d.html").stat().st_mtime_ns
    done = V.rebuild_views(foam_run)
    assert len(done) == 1 and (foam_run / "network_3d.html").stat().st_mtime_ns >= before
    p = dict(np.load(foam_run / "network" / "bone_skeleton_points.npz"))
    poly = pv.read(str(foam_run / "vtk" / "bone_network.vtp"))
    assert poly.n_cells == len(p["indptr"]) - 1
    isb = np.asarray(poly.cell_data["is_branch"])
    assert isb.sum() == p["kept"].sum() and (isb == 0).any()
    br = pd.read_csv(foam_run / "tables" / "branches.csv")
    assert set(np.unique(poly.cell_data["network_component"][isb == 1]).astype(int)) == set(br.network_component)
    assert (np.asarray(poly.cell_data["branch_length"])[isb == 0] == -1).all()


def test_marked_tunnels_are_compared_with_the_analysis(foam_run, tmp_path):
    """compare_tunnels.py: a marked pore of the analysis is 'captured', a mark inside solid bone is not."""
    import importlib.util
    import json
    import tifffile
    from pathlib import Path
    from scipy import ndimage as ndi
    script = Path(__file__).resolve().parent.parent / "compare_tunnels.py"
    if not script.exists():
        pytest.skip("compare_tunnels.py is not next to the tests")
    spec = importlib.util.spec_from_file_location("compare_tunnels", script)
    CT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(CT)
    meta = json.loads((foam_run / "run.json").read_text())
    bb = np.array(meta["qc"][0]["bbox"])
    comp = tifffile.imread(foam_run / "labels" / "bone_compartments.tif")
    vs = meta["config"]["voxel_size"]
    p = dict(np.load(foam_run / "network" / "bone_skeleton_points.npz"))
    br = pd.read_csv(foam_run / "tables" / "branches.csv")
    path = np.flatnonzero(p["kept"])[int(br.sort_values("length").branch.iloc[-1])]            # the longest branch
    a = np.round(p["coords"][p["indptr"][path]:p["indptr"][path + 1]] / vs).astype(int) - bb[:, 0]
    pore = comp == 3
    near = np.zeros(comp.shape, bool)
    near[tuple(a.T)] = True
    lab = np.zeros(meta["shape"], np.uint8)
    sub = lab[bb[0, 0]:bb[0, 1], bb[1, 0]:bb[1, 1], bb[2, 0]:bb[2, 1]]
    sub[ndi.binary_dilation(near, iterations=2) & pore] = 1                                       # tunnel 1: pore voxels along that branch
    e = ndi.distance_transform_edt(comp == 1)
    c = np.array(np.unravel_index(np.argmax(e), e.shape))
    sub[c[0] - 4:c[0] + 5, c[1] - 1:c[1] + 2, c[2] - 1:c[2] + 2] = 2                              # tunnel 2: inside solid bone
    assert (comp[sub == 2] == 1).all()
    tifffile.imwrite(tmp_path / "labels.tif", lab, compression="zlib")
    out = tmp_path / "check"
    t = CT.main([str(tmp_path / "labels.tif"), str(foam_run), "-o", str(out)])
    by = {x["tunnel"]: x for x in t}
    assert by[1]["verdict"] == "captured" and by[1]["in_pore"] == pytest.approx(1.0) and by[1]["covered"] > 0.9 and by[1]["n_branches"] >= 1
    assert by[2]["verdict"] == "not captured" and by[2]["classes"]["bone"] == pytest.approx(1.0) and by[2]["length_inside"] == 0
    assert (out / "tunnel_overlay_3d.html").exists() and (out / "tunnel_1_sections.png").exists() and (out / "tunnel_positions.png").exists()
    # the 3D file shows the whole pore network and flags the tunnels; with fewer points every path keeps both ends
    page = (out / "tunnel_overlay_3d.html").read_text(encoding="utf-8")
    assert "whole pore network (centre-line)" in page and "View: whole specimen" in page and "annotations" in page
    p_all = dict(np.load(foam_run / "network" / "bone_skeleton_points.npz"))
    ids = np.arange(len(p_all["indptr"]) - 1)
    (x, y, z), stride = CT.polylines(p_all, ids, max_points=3 * len(ids))
    assert stride > 1 and np.isnan(x).sum() == len(ids)
    lines = [np.c_[x, y, z][a:b] for a, b in zip(np.r_[0, np.flatnonzero(np.isnan(x))[:-1] + 1], np.flatnonzero(np.isnan(x)))]
    full, _ = CT.polylines(p_all, ids)
    full_lines = [np.c_[full[0], full[1], full[2]][a:b] for a, b in zip(np.r_[0, np.flatnonzero(np.isnan(full[0]))[:-1] + 1], np.flatnonzero(np.isnan(full[0])))]
    assert all(np.allclose(l[0], f[0]) and np.allclose(l[-1], f[-1]) for l, f in zip(lines, full_lines))
    assert pieces(lines) == pieces(full_lines)
    assert list(pd.read_csv(out / "tunnel_summary.csv").verdict) == ["captured", "not captured"]
    # the grid of the labels: twice as fine as the analysis is recognised; any other shape is refused, not guessed
    res = CT.read_results(foam_run)
    assert CT.grid_factor(tuple(2 * v for v in meta["shape"]), res) == 2
    with pytest.raises(SystemExit) as err:
        CT.grid_factor((7, 9, 11), res)
    assert "not on the same grid" in str(err.value)
