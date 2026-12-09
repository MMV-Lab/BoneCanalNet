"""3D visualisation of the pore network.

* ``network_3d.html``  - self-contained interactive scene (plotly): bone and
  marrow surfaces, centre-lines coloured by diameter / orientation class /
  cortical depth / network component, node types
* ``vtk/*.vtp``        - centre-lines (with radius and all branch attributes)
  and surfaces for ParaView / 3D Slicer / napari
* ``figures/render_*.png`` - off-screen renders with radius-true tubes (PyVista)

What is drawn.  The centre-line of the pore network consists of *branches*
(the rows of ``branches.csv``) and of *junction links*: short pieces of
centre-line inside a wide junction, which the analysis merges into one
junction node (``skeleton.build``).  A junction link is not a branch, but it is
what connects the branches that meet in that junction.  Both are drawn, so a
connected component is one connected object on the screen.  If a scene needs
more points than ``scene_max_points``, paths are drawn with fewer points (in
the end as straight lines between their two ends); only if that is not enough,
whole small components are left out, never a part of a component.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .plots import ORIENT, SERIES
from .segment import MACRO

log = logging.getLogger("bonecanalnet")


def _surface(mask, offset, vs, target=110, stride=1):
    """Smoothed iso-surface of a (possibly already sub-sampled) mask, in physical units."""
    from skimage.measure import marching_cubes
    s = int(max(1, np.ceil(max(mask.shape) / target)))
    sub = np.pad(mask[::s, ::s, ::s], 1).astype(np.float32)
    s *= stride
    if sub.max() == 0:
        return None
    from scipy.ndimage import gaussian_filter
    v, f, _, _ = marching_cubes(gaussian_filter(sub, 0.8), 0.5)
    v = ((v - 1) * s + np.asarray(offset)) * vs
    return v, f


def path_components(p, br):
    """Connected set and network component of every path of the centre-line,
    junction links included.

    Two paths are connected if they end in the same skeleton voxel.  Returns
    ``(sets, comp)``: the connected set of each path, and its
    ``network_component`` as in ``branches.csv`` (-1 for a set without any
    branch, i.e. a junction cluster on its own)."""
    from scipy import sparse
    from scipy.sparse import csgraph
    indptr = np.asarray(p["indptr"])
    npaths = len(indptr) - 1
    if npaths == 0:
        return np.empty(0, int), np.empty(0, int)
    ends = np.concatenate([indptr[:-1], indptr[1:] - 1])
    _, key = np.unique(np.asarray(p["coords"])[ends], axis=0, return_inverse=True)
    key = np.asarray(key).ravel()
    path = np.concatenate([np.arange(npaths), np.arange(npaths)])
    n = npaths + int(key.max()) + 1
    g = sparse.coo_matrix((np.ones(len(path), np.int8), (path, npaths + key)), shape=(n, n))
    _, lab = csgraph.connected_components(g, directed=False)
    _, sets = np.unique(lab[:npaths], return_inverse=True)
    sets = np.asarray(sets).ravel()
    comp = np.full(npaths, -1, int)
    kept = np.flatnonzero(np.asarray(p["kept"], bool))
    if br is not None and len(br) == len(kept) and "network_component" in br:
        set_comp = np.full(int(sets.max()) + 1, -1, int)
        set_comp[sets[kept]] = br.network_component.values.astype(int)
        comp = set_comp[sets]
        if (comp[kept] != br.network_component.values.astype(int)).any():       # must not happen: merging only contracts the graph
            log.warning("3D scene: centre-line pieces and network components disagree for %d branches",
                        int((comp[kept] != br.network_component.values).sum()))
    return sets, comp


def _polylines(p, max_points=350_000, sets=None):
    """Index arrays of the points to draw, for every path of the centre-line
    (branches and junction links).

    The picture must stay a correct picture of the network, so points are
    saved in this order: (1) fewer points along each path, both ends always
    kept, so that paths still meet where they meet; (2) if straight lines
    between the ends are still too many, whole connected sets are left out,
    smallest first, and never the largest.  A set is never drawn in part.
    Returns (list of index arrays, path of each array, info)."""
    indptr = np.asarray(p["indptr"])
    npts = np.diff(indptr)
    npaths = len(npts)
    info = {"n_paths": int(npaths), "n_drawn": 0, "stride": 1, "straight": False, "sets_left_out": 0, "length_left_out": 0.0}
    if npaths == 0:
        return [], np.empty(0, int), info

    def cost(stride):
        return np.maximum(-(-(npts - 1) // stride) + 1, 2) + 1          # points of a path at this stride, plus its separator

    lo, hi = 1, int(max(npts.max() - 1, 1))
    if cost(lo).sum() > max_points:
        while lo < hi:                                                   # smallest stride that fits
            mid = (lo + hi) // 2
            if cost(mid).sum() <= max_points:
                hi = mid
            else:
                lo = mid + 1
    stride = lo
    c = cost(stride)
    draw = np.ones(npaths, bool)
    if c.sum() > max_points and sets is not None and len(sets) == npaths:
        length = np.add.reduceat(np.asarray(p["dl"], float), indptr[:-1])
        set_len = np.bincount(sets, weights=length)
        set_cost = np.bincount(sets, weights=c)
        order = np.argsort(set_len, kind="stable")[:-1]                  # smallest first; the largest set always stays
        over = c.sum() - max_points
        n_out = int(np.searchsorted(np.cumsum(set_cost[order]), over) + 1)
        out = order[:min(n_out, len(order))]
        draw = ~np.isin(sets, out)
        info["sets_left_out"] = int(len(out))
        info["length_left_out"] = float(set_len[out].sum() / max(set_len.sum(), 1e-12))
    idx, ids = [], np.flatnonzero(draw)
    for i in ids:
        a, b = indptr[i], indptr[i + 1]
        ii = np.arange(a, b, stride)
        if ii[-1] != b - 1:
            ii = np.r_[ii, b - 1]
        idx.append(ii)
    info.update(n_drawn=int(len(ids)), stride=int(stride), straight=bool(stride >= max(npts.max() - 1, 1) and stride > 1))
    return idx, ids, info


LINK_COLOUR = "#b9b9b9"          # junction links where a colour would claim a property they do not have (orientation)


def _meshes(r, cfg):
    """Surfaces of one bone as (vertices (z, y, x) in physical units, faces, colour, opacity, name)."""
    out = []
    roi = r["roi"]
    comp = r.get("comp_coarse")
    if comp is not None:
        off = [s.start for s in roi.bbox]
        for mask, colr, op, nm in ((comp > 0, "#9c9c9c", 0.10, "bone surface"), (comp == MACRO, "#f2a600", 0.10, "macro void")):
            sf = _surface(mask & (comp != 6), off, cfg.voxel_size, stride=r["coarse_stride"])
            if sf is not None:
                out.append((sf[0], sf[1], colr, op, nm))
    for v, f, colr, op, nm in r.get("meshes") or []:                 # surfaces read back from a finished analysis
        out.append((np.asarray(v), np.asarray(f), colr, op, nm))
    return out


def build_scene(results, cfg):
    """The interactive scene as a plotly figure, and what was simplified (list of sentences)."""
    import plotly.graph_objects as go
    fig = go.Figure()
    groups = {"diameter": [], "orientation": [], "depth": [], "component": []}
    always = []
    dmax = max((np.percentile(2 * r["points"]["radius"], 97) for r in results if r["points"]), default=1.0)
    first = True
    shown = set()
    notes = []
    # one point budget for the whole scene, shared between the bones in proportion to their centre-lines
    budget = int(getattr(cfg, "scene_max_points", 400_000))
    n_pts = [int(len(r["points"]["coords"])) if r["points"] else 0 for r in results]
    f32 = np.float32
    for bi, r in enumerate(results):
        roi = r["roi"]
        for v, f, colr, op, nm in _meshes(r, cfg):
            fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 2], z=v[:, 1], i=f[:, 0], j=f[:, 1], k=f[:, 2], color=colr,
                                    opacity=op, name=f"{roi.name}: {nm}", hoverinfo="skip", showlegend=True,
                                    legendgroup=nm, flatshading=False))
            always.append(len(fig.data) - 1)
        p = r["points"]
        if not p:
            continue
        br = r["branches"]
        kept = np.asarray(p["kept"], bool)
        sets, comp_of = path_components(p, br)
        idx, ids, info = _polylines(p, max(int(budget * n_pts[bi] / max(sum(n_pts), 1)), 20_000), sets)
        if not idx:
            continue
        if info["straight"]:
            notes.append(f"{roi.name}: every path is drawn as a straight line between its two ends (connections are exact, curves are not)")
        elif info["stride"] > 1:
            notes.append(f"{roi.name}: paths are drawn with every {info['stride']}. point (connections are exact)")
        if info["sets_left_out"]:
            notes.append(f"{roi.name}: {info['sets_left_out']:,} small separate components ({100 * info['length_left_out']:.1f} % of the centre-line) "
                         "are not drawn; every component shown is complete")
        is_branch = kept[ids]

        def cat(arr, fill=np.nan):
            out = []
            for ii in idx:
                out.append(arr[ii]); out.append(np.array([fill], dtype=arr.dtype if arr.dtype.kind == "f" else float))
            return np.concatenate(out)
        c = np.asarray(p["coords"])
        x, y, z = cat(c[:, 0]), cat(c[:, 2]), cat(c[:, 1])
        dia = cat(2 * np.asarray(p["radius"]), 0.0)
        hov = f"{roi.name}<br>diameter %{{customdata:.2f}} {cfg.unit}<extra></extra>"
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", name=f"{roi.name}: pore network", customdata=dia,
                                   hovertemplate=hov, connectgaps=False,
                                   line=dict(width=4, color=dia, colorscale=[[0, "#9dc8f7"], [0.5, "#338ced"], [1, "#0e3d7e"]], cmin=0, cmax=dmax,
                                             showscale=first, colorbar=dict(title=f"diameter ({cfg.unit})", len=0.5, x=1.0))))
        groups["diameter"].append(len(fig.data) - 1)
        rd = cat(np.nan_to_num(np.asarray(p["radial_pos"]), nan=0.5), 0.5)
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", name=f"{roi.name}: depth", visible=False, connectgaps=False,
                                   customdata=rd, hovertemplate=f"{roi.name}<br>radial position %{{customdata:.2f}}<extra></extra>",
                                   line=dict(width=4, color=rd, colorscale=[[0, "#257de0"], [0.5, "#bdbdbd"], [1, "#ec4647"]], cmin=0, cmax=1,
                                             showscale=first, colorbar=dict(title="radial position<br>0 bone axis<br>1 outer surface", len=0.5, x=1.0))))
        groups["depth"].append(len(fig.data) - 1)

        def lines(parts, name, colour, group, legendgroup=None, show=True, width=4):
            xs = np.concatenate([np.r_[c[ii, 0], np.nan] for ii in parts]).astype(f32)
            ys = np.concatenate([np.r_[c[ii, 2], np.nan] for ii in parts]).astype(f32)
            zs = np.concatenate([np.r_[c[ii, 1], np.nan] for ii in parts]).astype(f32)
            fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name=name, legendgroup=legendgroup, showlegend=show, visible=False,
                                       connectgaps=False, hoverinfo="name", line=dict(width=width, color=colour)))
            groups[group].append(len(fig.data) - 1)

        # orientation classes: one trace per class (categorical colours, legend carries identity).  A junction
        # link has no direction of its own (it lies inside a junction) and is drawn in neutral grey.
        cls_pt = np.asarray(p["cls"])
        for cname, colr in ORIENT.items():
            parts = []
            for ii, isb in zip(idx, is_branch):
                if not isb:
                    continue
                m = cls_pt[ii] == cname
                if not m.any():
                    continue
                run = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))     # runs of consecutive points of this class
                for a, b in zip(run[::2], run[1::2]):
                    parts.append(ii[max(a - 1, 0):b + 1] if a > 0 else ii[a:b + 1])
            if parts:
                lines(parts, cname, colr, "orientation", legendgroup=cname, show=cname not in shown)
                shown.add(cname)
        links = [ii for ii, isb in zip(idx, is_branch) if not isb]
        if links:
            lines(links, "links inside junctions", LINK_COLOUR, "orientation", legendgroup="links", show="links" not in shown)
            shown.add("links")
        # network components (largest 7 + other), colour follows rank within bone; a junction link belongs to
        # the component of the branches it connects
        if len(br) and "network_component" in br:
            order = br.groupby("network_component").length.sum().sort_values(ascending=False).index.tolist()
            rank = {int(cid): k for k, cid in enumerate(order)}
            buckets = {}
            for ii, pth in zip(idx, ids):
                buckets.setdefault(min(rank.get(int(comp_of[pth]), 7), 7), []).append(ii)
            for k in sorted(buckets):
                nm = f"{roi.name}: component #{k + 1}" if k < 7 else f"{roi.name}: smaller components"
                lines(buckets[k], nm, SERIES[k] if k < 7 else "#9c9c9c", "component")
        nd = r["nodes"]
        if len(nd):
            for kind, colr, sym, lab in (("junction", "#191919", "circle", "junctions"),
                                         ("end_periosteal", "#ec4647", "diamond", "periosteal openings"),
                                         ("end_endosteal", "#6a4ce2", "diamond", "endosteal openings"),
                                         ("end_blind", "#9c9c9c", "circle", "blind ends")):
                d = nd[nd.kind == kind]
                if len(d) > 20000:
                    d = d.sample(20000, random_state=0)
                if len(d):
                    fig.add_trace(go.Scatter3d(x=d.z, y=d.x, z=d.y, mode="markers", name=lab, legendgroup=lab,
                                               showlegend=bi == 0, visible="legendonly" if kind in ("junction", "end_blind") else True,
                                               marker=dict(size=3.5 if kind.startswith("end_p") or kind.startswith("end_e") else 2.2,
                                                           color=colr, symbol=sym, line=dict(width=0)),
                                               hovertemplate=f"{lab}<br>degree %{{customdata}}<extra></extra>", customdata=d.degree))
                    always.append(len(fig.data) - 1)
        first = False
    ntr = len(fig.data)
    buttons = []
    for g, lab in (("diameter", "Colour: diameter"), ("orientation", "Colour: orientation class"),
                   ("depth", "Colour: radial position"), ("component", "Colour: network component")):
        vis = []
        for i in range(ntr):
            if i in always:
                vis.append(fig.data[i].visible if fig.data[i].visible is not None else True)
            else:
                vis.append(i in groups[g])
        buttons.append(dict(label=lab, method="update", args=[{"visible": vis}]))
    sub = ["The whole centre-line is drawn: branches and the short links inside junctions that connect them"] + notes
    fig.update_layout(
        template="plotly_white", margin=dict(l=0, r=0, t=100, b=0), height=820,
        title=dict(text="Pore network — drag to rotate, scroll to zoom, click legend entries to toggle"
                   + "<br><sup>" + "; ".join(sub) + "</sup>", font=dict(size=14), y=0.985, yanchor="top"),
        scene=dict(aspectmode="data", xaxis_title=f"axis 0 / z ({cfg.unit})", yaxis_title=f"axis 2 / x ({cfg.unit})",
                   zaxis_title=f"axis 1 / y ({cfg.unit})", camera=dict(eye=dict(x=0.3, y=-2.0, z=1.0))),
        legend=dict(x=0.0, y=0.98, bgcolor="rgba(255,255,255,0.7)", font=dict(size=11)),
        updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.0, xanchor="left", yanchor="bottom", buttons=buttons, showactive=True)])
    return fig, notes


def plotly_scene(results, cfg, path):
    fig, notes = build_scene(results, cfg)
    for n in notes:
        log.info("3D scene - %s", n)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    return str(path)


def vtk_export(results, cfg, out: Path):
    """Write centre-lines / surfaces as VTK PolyData and render PNGs."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    vs = cfg.voxel_size
    (out / "vtk").mkdir(parents=True, exist_ok=True)
    figs = {}
    tubes_all, surf_all = [], []
    for r in results:
        p, roi = r["points"], r["roi"]
        sf = None
        if r.get("comp_coarse") is not None:
            off = [s.start for s in roi.bbox]
            sf = _surface((r["comp_coarse"] > 0) & (r["comp_coarse"] != 6), off, vs, target=160, stride=r["coarse_stride"])
        elif r.get("meshes"):
            sf = r["meshes"][0][:2]
        if sf is not None:
            v, f = np.asarray(sf[0]), np.asarray(sf[1])
            mesh = pv.PolyData(v[:, ::-1].copy(), np.c_[np.full(len(f), 3), f].ravel())
            mesh.save(str(out / "vtk" / f"{roi.name}_surface.vtp"))
            surf_all.append(mesh)
        if not p:
            continue
        # the whole centre-line: one cell per path, branches and junction links (cell data `is_branch`)
        indptr, kept = np.asarray(p["indptr"]), np.asarray(p["kept"], bool)
        br = r["branches"]
        npaths = len(indptr) - 1
        cells = [np.r_[indptr[i + 1] - indptr[i], np.arange(indptr[i], indptr[i + 1])] for i in range(npaths)]
        poly = pv.PolyData(np.asarray(p["coords"])[:, ::-1].copy(), lines=np.concatenate(cells))
        poly.point_data["radius"] = np.asarray(p["radius"])
        poly.point_data["diameter"] = 2 * np.asarray(p["radius"])
        poly.point_data["phi"] = np.asarray(p["phi"])
        poly.point_data["radial_pos"] = np.nan_to_num(np.asarray(p["radial_pos"]), nan=-1)
        poly.cell_data["is_branch"] = kept.astype(np.uint8)          # 0: link inside a junction (not a row of branches.csv)
        _, comp_of = path_components(p, br)
        poly.cell_data["network_component"] = comp_of.astype(float)
        if len(br) == int(kept.sum()):
            def full(values, fill=-1.0):                             # branch attribute on every cell; links get the fill value
                out = np.full(npaths, fill, float)
                out[kept] = np.nan_to_num(np.asarray(values, float), nan=fill)
                return out
            for col in ("length", "tortuosity", "phi", "theta", "branch"):
                if col in br:
                    poly.cell_data[f"branch_{col}"] = full(br[col].values)
            code = {"longitudinal": 0, "radial": 1, "circumferential": 2, "oblique": 3}
            poly.cell_data["orientation_class"] = full(br.orientation.map(code).values)
        poly.save(str(out / "vtk" / f"{roi.name}_network.vtp"))
        try:        # radius-true tubes for small networks, plain lines for large ones
            tubes_all.append(poly.tube(scalars="radius", absolute=True, n_sides=8) if poly.n_points < 250_000 else poly)
        except Exception:
            tubes_all.append(poly)
    try:
        if tubes_all:
            dmax = max(float(np.percentile(t["diameter"], 97)) for t in tubes_all)
            for view, name in (("xz", "side"), ("iso", "oblique")):
                pl = pv.Plotter(off_screen=True, window_size=(1800, 1300))
                pl.set_background("white")
                for s in surf_all:
                    pl.add_mesh(s, color="#bdbdbd", opacity=0.12, smooth_shading=True)
                for k, t in enumerate(tubes_all):
                    pl.add_mesh(t, scalars="diameter", cmap="viridis", clim=(0, dmax), smooth_shading=True,
                                ambient=0.35, show_scalar_bar=(k == 0), line_width=1.5,
                                scalar_bar_args=dict(title=f"pore diameter ({cfg.unit})", color="black",
                                                     vertical=True, position_x=0.9, position_y=0.25,
                                                     height=0.5, width=0.05))
                if view == "xz":
                    pl.view_xz()
                else:
                    pl.view_isometric()
                pl.reset_camera()
                pl.camera.zoom(1.35)
                f = out / "figures" / f"render_{name}.png"
                f.parent.mkdir(exist_ok=True)
                pl.screenshot(str(f))
                pl.close()
                figs[f"render_{name}"] = str(f)
    except Exception as e:  # rendering needs OpenGL/OSMesa - export still succeeded
        log.warning("off-screen rendering unavailable (%s) - VTK files were written", str(e)[:120])
    return figs


def all_views(results, cfg, out: Path):
    figs = {}
    try:
        figs["network_3d_html"] = plotly_scene(results, cfg, Path(out) / "network_3d.html")
    except Exception as e:
        log.exception("plotly scene failed: %s", e)
    try:
        figs.update(vtk_export(results, cfg, Path(out)))
    except Exception as e:
        log.warning("VTK export skipped: %s", str(e)[:200])
    return figs


class _Bone:
    """Stand-in for the region of a bone when views are rebuilt from files."""
    def __init__(self, name):
        self.name, self.bbox = name, None


def load_results(folder):
    """What the views need, read back from the folder of a finished analysis.
    Returns (results, cfg)."""
    import json
    import pandas as pd
    from .config import Config
    folder = Path(folder)
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    cfg = Config.from_dict(meta["config"])
    br_all = pd.read_csv(folder / "tables" / "branches.csv") if (folder / "tables" / "branches.csv").exists() else pd.DataFrame()
    nd_all = pd.read_csv(folder / "tables" / "nodes.csv") if (folder / "tables" / "nodes.csv").exists() else pd.DataFrame()
    bones = [b for b in pd.read_csv(folder / "summary.csv").bone if b != "all"]
    results = []
    for b in bones:
        f = folder / "network" / f"{b}_skeleton_points.npz"
        pts = dict(np.load(f)) if f.exists() else {}
        meshes = []
        f = folder / "network" / f"{b}_surface_regions.npz"
        if f.exists():
            sf = np.load(f)
            meshes.append((sf["verts"], sf["faces"], "#9c9c9c", 0.10, "bone surface"))
        results.append({"roi": _Bone(b), "points": pts, "meshes": meshes,
                        "branches": br_all[br_all.bone == b].reset_index(drop=True) if len(br_all) else br_all,
                        "nodes": nd_all[nd_all.bone == b].reset_index(drop=True) if len(nd_all) else nd_all})
    return results, cfg


def rebuild_views(folder, vtk=True, max_points=None):
    """Write ``network_3d.html`` (and the VTK files) of an analysed specimen
    again, from its tables.  Nothing is computed anew and no result changes;
    use it after an update of the viewer.  ``folder``: a specimen folder, or a
    study folder (all its specimens).  Returns the list of scenes written."""
    folder = Path(folder)
    if not (folder / "run.json").exists():
        subs = sorted(d for d in (folder / "specimens" if (folder / "specimens").is_dir() else folder).iterdir()
                      if d.is_dir() and (d / "run.json").exists())
        if not subs:
            raise FileNotFoundError(f"no analysed specimen (run.json) in {folder}")
        return [x for d in subs for x in rebuild_views(d, vtk, max_points)]
    results, cfg = load_results(folder)
    if max_points:
        cfg.scene_max_points = int(max_points)
    if not any(r["points"] for r in results):
        log.warning("%s: no centre-line stored (network/*_skeleton_points.npz) - the scene cannot be rebuilt", folder)
        return []
    out = plotly_scene(results, cfg, folder / "network_3d.html")
    log.info("3D scene written: %s", out)
    if vtk:
        try:
            vtk_export(results, cfg, folder)
        except Exception as e:
            log.warning("VTK export skipped: %s", str(e)[:200])
    return [out]
