"""Does the analysis see the tunnels that somebody marked by hand?

    python compare_tunnels.py  TUNNELS.tif  SPECIMEN_FOLDER  [--mode network|tunnel|both]  [-o OUTPUT_FOLDER]

TUNNELS.tif       a label volume on the grid of the scan: 0 = nothing, 1, 2, ... = one
                  number per marked tunnel (a plain mask with one value works too).
SPECIMEN_FOLDER   the results of that scan (the folder with run.json, e.g.
                  <study>/specimens/<name>).

--mode network    (default) the marked tunnels against the WHOLE pore network of the analysis:
                  its pore space and its centre-line.  Files go to OUTPUT_FOLDER itself.
--mode tunnel     the marked tunnels against the JOINT TUNNELS of the analysis only: the pore space is
                  the entries of the joint tunnels and blind tunnels (SPECIMEN_FOLDER/joint_tunnels/
                  tunnel_labels.tif, blind_tunnel_labels.tif; with --windows also window_labels.tif),
                  the network is the centre-line inside those entries.  All other pore space counts as
                  "pore space outside the tunnel entries".  For every marked tunnel the entries it
                  coincides with are named, with their numbers of tunnels.csv, and the overlap is
                  measured (share of the marked volume inside the entry, share of the entry inside the
                  marked volume, Dice).  A marked tunnel is "captured" if at least half of the best entry
                  lies in it or at least half of it lies in that entry, "partly captured" from one fifth.  Files go to OUTPUT_FOLDER/tunnel.  The specimen must have its
                  tunnel analysis (run_analysis.py with JOINT_TUNNELS = True, or `bonecanalnet tunnels`).
--mode both       both comparisons: OUTPUT_FOLDER/network and OUTPUT_FOLDER/tunnel.

Written for each comparison (OUTPUT_FOLDER defaults to SPECIMEN_FOLDER/tunnel_check):

    report.html               START HERE: the verdict for every marked tunnel, the numbers, the figures
                              below and the link to the 3D view.  With --mode both, OUTPUT_FOLDER/report.html
                              puts the two comparisons side by side and links to both reports.
    tunnel_overlay_3d.html    the marked tunnels drawn over the whole pore network of the analysis.
                              It opens on the whole specimen with a labelled diamond on every tunnel;
                              the buttons go to each tunnel, where the centre-line and the pore space
                              of the analysis are drawn in full detail, and back.  Rotate, zoom, and
                              switch every part on and off in the legend.
    tunnel_positions.png      where the tunnels lie in the bones, in three views
    tunnel_<n>_sections.png   three sections through each tunnel: what the analysis took for
                              bone and for pore, the outline of the marked tunnel, the centre-line
    tunnel_summary.csv        the numbers of the report, and more, one row per tunnel

The console only says where the reports were written.

How the two are put on the same grid.  The results are in physical units
(voxel index of the analysed volume x its voxel size).  The label volume must
have the shape of the scan that was analysed, or that shape times the
down-sampling factor of the analysis; the factor is found from the two shapes.
If the labels were drawn on a cropped copy of the scan, give the position of
its first voxel in the scan with --offset Z Y X.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# classes of <bone>_compartments.tif
CLASSES = {0: "exterior", 1: "bone", 2: "macro void", 3: "pore network", 4: "closed pores",
           5: "excluded void (film, surface roughness, noise)", 6: "another bone", 7: "void"}
OUTSIDE = 255                                   # not inside the bounding box of any analysed bone
PRIORITY = {3: 6, 2: 5, 4: 4, 5: 3, 7: 3, 1: 2, 0: 1, 6: 0, OUTSIDE: -1}     # which bone's answer counts where boxes overlap
TUNNEL_CAPTURED, TUNNEL_PARTLY = 0.5, 0.2       # --mode tunnel: overlap with the best entry (the larger of the two shares) for "captured" / "partly captured"
REST = 2                                        # --mode tunnel: pore network outside the tunnel entries (drawn like other void)
TUNNEL_NAMES = {2: "pore space outside the tunnel entries", 3: "tunnel entries"}
TUNNEL_WORDS = [("whole pore network", "joint tunnels"), ("pore network of the analysis", "joint tunnels of the analysis"),
                ("pore space of the analysis", "tunnel entries of the analysis"),
                ("pore network", "tunnel entries"), ("other void (analysis): closed, excluded", "other pore space and void (analysis): not a tunnel entry")]


def _t(res, text):
    """The same sentence for the comparison at hand: in --mode tunnel 'pore network' reads 'tunnel entries'."""
    if res.get("mode") == "tunnel":
        for a, b in TUNNEL_WORDS:
            text = text.replace(a, b)
    return text


def class_name(res, v):
    if v == OUTSIDE:
        return "outside the analysed bones"
    return (res.get("class_names") or {}).get(int(v), CLASSES.get(int(v), "outside the analysed bones"))


def zoom(a, e):
    """Relayout arguments that zoom the 3D scene to a box (z, y, x).  The scene box gets the proportions of the zoomed
    ranges; with those of the whole data a part of the specimen would be drawn stretched."""
    a, e = np.asarray(a, float), np.asarray(e, float)
    ext = np.maximum(e - a, 1e-6)
    r = 1.3 * ext / ext.max()
    return {"scene.xaxis.range": [float(a[0]), float(e[0])], "scene.yaxis.range": [float(a[2]), float(e[2])], "scene.zaxis.range": [float(a[1]), float(e[1])],
            "scene.xaxis.autorange": False, "scene.yaxis.autorange": False, "scene.zaxis.autorange": False,
            "scene.aspectmode": "manual", "scene.aspectratio": {"x": float(r[0]), "y": float(r[2]), "z": float(r[1])}}


TUNNEL_COLOURS = ["#f28e2b", "#d62fbf", "#59a14f", "#b07aa1", "#edc948", "#17becf", "#9c755f", "#e15759"]


def say(text=""):
    print(text, flush=True)


# ----------------------------------------------------------------------------- reading
def read_labels(path, allow_empty=False):
    """Non-zero voxels of a label volume without loading it whole.
    Returns (coordinates (n, 3) as z, y, x; label of each; shape)."""
    import tifffile
    path = Path(path)
    if path.suffix.lower() == ".npy":
        vol = np.load(path, mmap_mode="r")
    else:
        try:
            vol = tifffile.memmap(str(path), mode="r")          # uncompressed, contiguous files: read in place
            with tifffile.TiffFile(str(path)) as t:
                if tuple(vol.shape) != tuple(t.series[0].shape):
                    vol = None
        except Exception:
            vol = None                                           # anything else: slice by slice, below
    if vol is not None:
        if vol.ndim != 3:
            sys.exit(f"{path.name}: a 3D volume is needed, this file has the shape {vol.shape}")
        zs, ys, xs, vs = [], [], [], []
        step = max(1, int(2e8 // max(vol.shape[1] * vol.shape[2], 1)))
        for a in range(0, vol.shape[0], step):
            blk = np.asarray(vol[a:a + step])
            z, y, x = np.nonzero(blk)
            if len(z):
                zs.append(z + a); ys.append(y); xs.append(x); vs.append(blk[z, y, x])
        shape = tuple(int(s) for s in vol.shape)
    else:                                                        # compressed TIFF: slice by slice
        with tifffile.TiffFile(str(path)) as t:
            s = t.series[0]
            shape = tuple(int(v) for v in s.shape)
            if len(shape) == 2 and len(t.pages) > 1 and all(tuple(pg.shape) == shape for pg in (t.pages[0], t.pages[len(t.pages) - 1])):
                shape = (len(t.pages),) + shape                  # a stack written page by page: the pages are the slices
            if len(shape) != 3:
                sys.exit(f"{path.name}: a 3D volume is needed, this file has the shape {s.shape}")
            zs, ys, xs, vs = [], [], [], []
            if len(t.pages) == shape[0]:
                for a in range(shape[0]):
                    blk = t.pages[a].asarray()
                    y, x = np.nonzero(blk)
                    if len(y):
                        zs.append(np.full(len(y), a)); ys.append(y); xs.append(x); vs.append(blk[y, x])
            else:
                blk = s.asarray()
                z, y, x = np.nonzero(blk)
                zs, ys, xs, vs = [z], [y], [x], [blk[z, y, x]]
    if not zs:
        if allow_empty:
            return np.zeros((0, 3), np.int64), np.zeros(0, np.int64), shape
        sys.exit(f"{path.name}: the volume holds no marked voxel (all values are 0)")
    C = np.c_[np.concatenate(zs), np.concatenate(ys), np.concatenate(xs)].astype(np.int64)
    return C, np.concatenate(vs).astype(np.int64), shape


def read_results(folder):
    """The parts of a finished analysis that the comparison needs."""
    import pandas as pd
    folder = Path(folder)
    if not (folder / "run.json").exists():
        sys.exit(f"{folder} is not the result folder of a specimen (no run.json in it).\n"
                 "Give the folder of one specimen, for example <study>/specimens/<name>.")
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    cfg = meta.get("config", {})
    res = {"folder": folder, "meta": meta, "unit": cfg.get("unit", "vox"), "shape": tuple(meta.get("shape") or ()),
           "specimen": meta.get("specimen") or folder.name, "bones": [], "version": (meta.get("versions") or {}).get("bonecanalnet", "?")}
    for q in meta.get("qc") or []:
        name = q["bone"]
        b = {"name": name, "bbox": np.array(q["bbox"], int), "points": None, "surface": None,
             "labels": folder / "labels" / f"{name}_compartments.tif"}
        f = folder / "network" / f"{name}_skeleton_points.npz"
        if f.exists():
            p = np.load(f)
            b["points"] = {k: np.asarray(p[k]) for k in ("coords", "indptr", "kept", "radius", "dl", "path")}
        f = folder / "network" / f"{name}_surface_regions.npz"
        if f.exists():
            s = np.load(f)
            b["surface"] = (np.asarray(s["verts"], float), np.asarray(s["faces"], int))
        if not b["labels"].exists():                             # a specimen analysed with `analysis: joint_tunnels` keeps them under this name
            alt = folder / "labels" / f"{name}_compartments_whole_pore_space.tif"
            b["labels"] = alt if alt.exists() else None
        res["bones"].append(b)
    if not any(b["points"] is not None for b in res["bones"]):
        sys.exit(f"{folder}: no centre-line of the pore network is stored (network/*_skeleton_points.npz).")
    for name, key in (("branches", "branches.csv"), ("nodes", "nodes.csv")):
        f = folder / "tables" / key
        res[name] = pd.read_csv(f) if f.exists() else None
    # voxel size of the analysed grid, in the unit of the results: every coordinate is a whole multiple of it
    c = np.concatenate([np.unique(b["points"]["coords"][:, 0]) for b in res["bones"] if b["points"] is not None])
    d = np.diff(np.unique(c.astype(np.float64)))
    vs = float(np.min(d[d > 1e-6 * max(float(c.max()), 1.0)]))
    cands = [float(cfg.get("voxel_size", vs)), float(cfg.get("voxel_size", vs)) * int(cfg.get("downsample", 1) or 1)]
    near = min(cands, key=lambda v: abs(v - vs))
    res["voxel"] = near if abs(near - vs) < 0.01 * vs else vs
    return res


def grid_factor(seg_shape, res, factor=None, offset=(0, 0, 0)):
    """Voxels of the label volume per voxel of the analysed volume (1 unless the analysis was down-sampled)."""
    if factor:
        return int(factor)
    if not res["shape"]:
        return 1
    off = np.asarray(offset)
    if np.any(off != 0):                         # a cropped label volume: its shape says nothing; assume the same resolution as the scan
        down = int((res["meta"].get("config") or {}).get("downsample", 1) or 1)
        return down
    ratio = np.array(seg_shape, float) / np.array(res["shape"], float)
    k = int(round(float(np.median(ratio))))
    ok = k >= 1 and all(0 <= s - k * r < k + 1 for s, r in zip(seg_shape, res["shape"]))
    if not ok:
        sys.exit("The label volume and the analysed scan are not on the same grid:\n"
                 f"  label volume   {tuple(seg_shape)} voxels\n"
                 f"  analysed scan  {tuple(res['shape'])} voxels"
                 + (f"  (down-sampled x{(res['meta'].get('config') or {}).get('downsample')})" if (res['meta'].get('config') or {}).get('downsample', 1) not in (1, None) else "") + "\n"
                 "Is this the result folder of the scan the labels were drawn on?\n"
                 "If the labels were drawn on a cropped copy of the scan, give the position of its first voxel: --offset Z Y X")
    return k


# ----------------------------------------------------------------------------- one tunnel
def restrict_points(p, inside):
    """The centre-line points that lie inside the tunnel entries, as paths of their own: a path of the whole network
    that leaves an entry and comes back gives two.  ``row`` keeps the row of branches.csv of every path (-1: a link
    inside a junction)."""
    inside = np.asarray(inside, bool)
    pid = np.asarray(p["path"])
    kept = np.asarray(p["kept"], bool)
    row_of = np.where(kept, np.cumsum(kept) - 1, -1)
    ii = np.flatnonzero(inside)
    if not len(ii):
        return {"coords": p["coords"][:0], "indptr": np.zeros(1, np.int64), "kept": np.zeros(0, bool), "radius": p["radius"][:0], "dl": p["dl"][:0],
                "path": pid[:0], "row": np.zeros(0, np.int64)}
    start = np.r_[True, (np.diff(ii) != 1) | (pid[ii][1:] != pid[ii][:-1])]      # a new run: a gap, or another path
    new = np.cumsum(start) - 1
    first = ii[start]
    return {"coords": p["coords"][ii], "indptr": np.r_[np.flatnonzero(start), len(ii)].astype(np.int64), "kept": kept[pid[first]],
            "radius": p["radius"][ii], "dl": p["dl"][ii], "path": new, "row": row_of[pid[first]]}


def tunnel_results(res, windows=False):
    """The same specimen with the joint tunnels as the only pore space and network (--mode tunnel)."""
    import pandas as pd
    folder = res["folder"] / "joint_tunnels"
    files = [("tunnel", folder / "tunnel_labels.tif"), ("blind tunnel", folder / "blind_tunnel_labels.tif")] + ([("window", folder / "window_labels.tif")] if windows else [])
    if not (folder / "tunnels.csv").exists() or not files[0][1].exists():
        sys.exit(f"--mode tunnel: {folder} holds no tunnel analysis (tunnels.csv, tunnel_labels.tif).\n"
                 f"Run it first: `bonecanalnet tunnels \"{res['folder']}\" -c <settings.yaml>`, or run_analysis.py with JOINT_TUNNELS = True.")
    shape = tuple(res["shape"])
    flat, ids, kinds, used = [], [], [], []
    for n, (kind, f) in enumerate(files):
        if not f.exists():
            continue
        C, V, shp = read_labels(f, allow_empty=True)
        if tuple(shp) != shape:
            sys.exit(f"{f}: shape {tuple(shp)} is not that of the analysed scan {shape}; the tunnel analysis belongs to another run of this specimen.")
        used.append(f.name)
        if len(C):
            flat.append(np.ravel_multi_index(C.T, shape)); ids.append(V.astype(np.int64)); kinds.append(np.full(len(V), n, np.int8))
    flat = np.concatenate(flat) if flat else np.zeros(0, np.int64)
    ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
    kinds = np.concatenate(kinds) if kinds else np.zeros(0, np.int8)
    o = np.argsort(flat, kind="stable")
    view = dict(res, mode="tunnel", class_names=TUNNEL_NAMES, context_bones=res["bones"], entry_flat=flat[o], entry_id=ids[o], entry_kind=kinds[o], entry_files=used,
                kind_names=[k for k, _ in files], table=pd.read_csv(folder / "tunnels.csv"))
    vs = res["voxel"]
    view["bones"] = []
    for b in res["bones"]:
        b2 = dict(b)
        if b["points"] is not None:
            idx = np.rint(b["points"]["coords"].astype(np.float64) / vs).astype(np.int64)
            b2["points"] = restrict_points(b["points"], entry_at(view, idx) > 0)
        view["bones"].append(b2)
    return view


def entry_at(res, idx):
    """Number of the tunnel entry at voxels of the analysed grid (0: none)."""
    idx = np.asarray(idx, np.int64)
    shape = np.array(res["shape"])
    out = np.zeros(len(idx), np.int64)
    ef = res["entry_flat"]
    ok = np.all((idx >= 0) & (idx < shape), axis=1)
    if not len(ef) or not ok.any():
        return out
    f = np.ravel_multi_index(idx[ok].T, tuple(shape))
    j = np.minimum(np.searchsorted(ef, f), len(ef) - 1)
    hit = ef[j] == f
    ii = np.flatnonzero(ok)
    out[ii[hit]] = res["entry_id"][j[hit]]
    return out


def classes_at(res, idx):
    """Class that the analysis gave to each voxel (index in the analysed grid): CLASSES, or OUTSIDE."""
    import tifffile
    out = np.full(len(idx), OUTSIDE, np.uint8)
    rank = np.full(len(idx), PRIORITY[OUTSIDE])
    have = False
    for b in res["bones"]:
        if b["labels"] is None:
            continue
        have = True
        lo, hi = b["bbox"][:, 0], b["bbox"][:, 1]
        inside = np.all((idx >= lo) & (idx < hi), axis=1)
        if not inside.any():
            continue
        loc = idx[inside] - lo
        z0, z1 = int(loc[:, 0].min()), int(loc[:, 0].max()) + 1
        blk = tifffile.imread(str(b["labels"]), key=range(z0, z1))
        blk = blk[None] if blk.ndim == 2 else blk
        c = blk[loc[:, 0] - z0, loc[:, 1], loc[:, 2]]
        r = np.array([PRIORITY.get(int(v), 0) for v in c])
        ii = np.flatnonzero(inside)
        better = r > rank[ii]
        out[ii[better]] = c[better]; rank[ii[better]] = r[better]
    if have and res.get("entry_flat") is not None:               # --mode tunnel: only the entries are "pore network"
        out[(out == 3) & (entry_at(res, idx) == 0)] = REST
    return out if have else None


def local_block(res, lo, hi):
    """Classes of the analysis in a box of the analysed grid (lo inclusive, hi exclusive); OUTSIDE where no bone was analysed."""
    import tifffile
    lo, hi = np.asarray(lo), np.asarray(hi)
    out = np.full(tuple(hi - lo), OUTSIDE, np.uint8)
    have = False
    for b in res["bones"]:
        if b["labels"] is None:
            continue
        have = True
        blo, bhi = b["bbox"][:, 0], b["bbox"][:, 1]
        a, e = np.maximum(lo, blo), np.minimum(hi, bhi)
        if np.any(e <= a):
            continue
        blk = tifffile.imread(str(b["labels"]), key=range(int(a[0] - blo[0]), int(e[0] - blo[0])))
        blk = blk[None] if blk.ndim == 2 else blk
        blk = blk[:, a[1] - blo[1]:e[1] - blo[1], a[2] - blo[2]:e[2] - blo[2]]
        tgt = out[a[0] - lo[0]:e[0] - lo[0], a[1] - lo[1]:e[1] - lo[1], a[2] - lo[2]:e[2] - lo[2]]
        rk = np.vectorize(lambda v: PRIORITY.get(int(v), 0))
        better = rk(blk) > rk(tgt)
        tgt[better] = blk[better]
    if have and res.get("entry_flat") is not None:               # --mode tunnel: only the entries are "pore network"
        pore = out == 3
        keep = np.zeros(out.shape, bool)
        ef, shape = res["entry_flat"], tuple(res["shape"])
        if len(ef):
            a_ = np.ravel_multi_index(np.clip(lo, 0, np.array(shape) - 1), shape)
            e_ = np.ravel_multi_index(np.clip(hi - 1, 0, np.array(shape) - 1), shape)
            q = np.array(np.unravel_index(ef[np.searchsorted(ef, a_):np.searchsorted(ef, e_, side="right")], shape)).T
            q = q[np.all((q >= lo) & (q < hi), axis=1)] - lo
            keep[q[:, 0], q[:, 1], q[:, 2]] = True
        out[pore & ~keep] = REST
    return out if have else None


def tunnel_axis_points(mask):
    """Centre-line of a marked tunnel (voxels of its own skeleton) with the tunnel radius there, in voxels of the mask."""
    from scipy import ndimage as ndi
    from skimage import morphology as mo
    m = np.pad(mask, 2)
    try:
        sk = mo.skeletonize(m, method="lee")
    except TypeError:
        sk = mo.skeletonize_3d(m)
    sk = np.asarray(sk) > 0
    if not sk.any():                                             # a blob without a skeleton: its centre
        c = np.round(np.argwhere(m).mean(0)).astype(int)
        sk[tuple(c)] = True
    r = ndi.distance_transform_edt(m)
    pts = np.argwhere(sk)
    return pts - 2, r[sk]


def examine(lab, vox, res, k, offset, tol_vox):
    """Everything about one marked tunnel.  ``vox``: its voxels in the label volume (z, y, x)."""
    from scipy.spatial import cKDTree
    vs = res["voxel"]                                            # analysed voxel, in result units
    vseg = vs / k                                                # voxel of the label volume
    scan = vox + np.asarray(offset)                              # index in the scan
    phys = ((scan + 0.5) / k - 0.5) * vs                         # centre of each marked voxel, as the results count
    idx_an = scan // k                                           # voxel of the analysed grid that holds it
    out = {"tunnel": int(lab), "voxels": int(len(vox)), "volume": float(len(vox) * vseg ** 3)}
    c = phys.mean(0)
    u, s, vt = np.linalg.svd(phys - c, full_matrices=False)
    t = (phys - c) @ vt[0]
    out["length"] = float(t.max() - t.min() + vseg)
    out["width"] = float(2 * np.sqrt(out["volume"] / max(out["length"], vseg) / np.pi))
    out["centre"] = c
    out["lo"], out["hi"] = phys.min(0), phys.max(0)
    # ---- which class did the analysis give to these voxels?
    cls = classes_at(res, idx_an)
    out["classes"] = None
    if cls is not None:
        vals, cnt = np.unique(cls, return_counts=True)
        out["classes"] = {class_name(res, v): float(n / len(cls)) for v, n in zip(vals, cnt)}
    pore_name = class_name(res, 3)
    out["pore_name"] = pore_name
    out["in_pore"] = None if out["classes"] is None else out["classes"].get(pore_name, 0.0)
    # ---- --mode tunnel: which entries does the marked volume coincide with, and how well?
    out["found"] = []
    if res.get("entry_flat") is not None:
        shape = tuple(res["shape"])
        ok = np.all((idx_an >= 0) & (idx_an < np.array(shape)), axis=1)
        A = np.unique(np.ravel_multi_index(idx_an[ok].T, shape))             # the marked volume on the analysed grid
        eid = entry_at(res, idx_an)
        sizes = dict(zip(*np.unique(res["entry_id"], return_counts=True)))
        tab = res["table"].set_index("tunnel")
        j = np.minimum(np.searchsorted(res["entry_flat"], A), max(len(res["entry_flat"]) - 1, 0))
        hitA = (res["entry_flat"][j] == A) if len(res["entry_flat"]) else np.zeros(len(A), bool)
        idA = res["entry_id"][j[hitA]] if hitA.any() else np.zeros(0, np.int64)
        for e_, n_marked in sorted(zip(*np.unique(eid[eid > 0], return_counts=True)), key=lambda x: -x[1]):
            n_common = int((idA == e_).sum())
            row = tab.loc[e_] if e_ in tab.index else None
            kind = "?" if row is None else ("joint tunnel" if bool(row.get("selected", False)) else "blind tunnel" if bool(row.get("blind_tunnel", False))
                                            else "window" if bool(row.get("window", False)) else str(row.get("kind", "?")))
            out["found"].append({"entry": int(e_), "kind": kind, "marked_inside_entry": float(n_marked / len(vox)),
                                 "entry_inside_marked": float(n_common / max(sizes.get(e_, 1), 1)), "dice": float(2 * n_common / (len(A) + sizes.get(e_, 0))),
                                 "width": float(row["median_diameter"] if row is not None and kind == "blind tunnel" else row["throat_diameter"]) if row is not None else np.nan,
                                 "length": float(row["length"]) if row is not None else np.nan})
        out["nearest"] = None
        if not out["found"]:
            cnt = res["table"]
            cnt = cnt[cnt.tunnel.isin(np.unique(res["entry_id"]))] if len(cnt) else cnt
            if len(cnt):
                d = np.linalg.norm(cnt[["z", "y", "x"]].to_numpy(float) - c, axis=1)
                out["nearest"] = (int(cnt.tunnel.iloc[int(np.argmin(d))]), float(d.min()))
    # ---- bone that holds it
    out["bone"] = "-"
    best = 0
    for b in res["bones"]:
        n = int(np.all((idx_an >= b["bbox"][:, 0]) & (idx_an < b["bbox"][:, 1]), axis=1).sum())
        if n > best:
            best, out["bone"] = n, b["name"]
    # ---- centre-line of the analysis inside the marked tunnel
    tree = cKDTree(phys)
    tol = tol_vox * vs + 0.87 * vseg                             # half the diagonal of a marked voxel, plus the tolerance
    out.update(length_inside=0.0, length_branches=0.0, n_branches=0, branches=[], diameter_analysis=np.nan, inside_points=[])
    radii, near_pts, near_r = [], [], []
    for b in res["bones"]:
        p = b["points"]
        if p is None:
            continue
        co = p["coords"].astype(np.float64)
        box = np.all((co >= out["lo"] - 3 * tol) & (co <= out["hi"] + 3 * tol), axis=1)
        if not box.any():
            continue
        ii = np.flatnonzero(box)
        d, _ = tree.query(co[ii], k=1, distance_upper_bound=tol)
        ins = ii[np.isfinite(d)]
        if len(ins):
            dl = p["dl"][ins].astype(float)
            pid = p["path"][ins]
            kept = np.asarray(p["kept"], bool)
            out["length_inside"] += float(dl.sum())
            out["length_branches"] += float(dl[kept[pid]].sum())
            radii.append(p["radius"][ins].astype(float))
            out["inside_points"].append((b["name"], ins))
            # rows of branches.csv: the n-th branch of a bone is its n-th kept path
            row_of = p["row"] if "row" in p else np.cumsum(kept) - 1          # --mode tunnel: paths are pieces of branches
            for q in np.unique(pid[kept[pid]]):
                r_ = next((x for x in out["branches"] if x["bone"] == b["name"] and x["branch"] == int(row_of[q])), None)
                if r_ is None:
                    out["branches"].append({"bone": b["name"], "branch": int(row_of[q]), "length_inside": float(dl[pid == q].sum())})
                else:
                    r_["length_inside"] += float(dl[pid == q].sum())
        near_pts.append(co[ii]); near_r.append(p["radius"][ii].astype(float))
    out["n_branches"] = len(out["branches"])
    if radii:
        out["diameter_analysis"] = float(2 * np.median(np.concatenate(radii)))
    # ---- along the tunnel's own centre-line: is there a centre-line of the analysis?
    lo = vox.min(0)
    mask = np.zeros(tuple(vox.max(0) - lo + 1), bool)
    mask[tuple((vox - lo).T)] = True
    ax_vox, ax_r = tunnel_axis_points(mask)
    ax_phys = ((ax_vox + lo + np.asarray(offset) + 0.5) / k - 0.5) * vs
    out["axis"] = ax_phys
    out["covered"] = 0.0
    out["dist_median"] = np.nan
    if near_pts:
        net = cKDTree(np.vstack(near_pts))
        d, _ = net.query(ax_phys, k=1)
        reach = np.maximum(ax_r * vseg, 2 * vs)                  # within the tunnel, or two analysed voxels
        out["covered"] = float((d <= reach).mean())
        out["axis_covered"] = d <= reach
        d2, j = net.query(phys, k=1)
        out["dist_median"] = float(np.median(d2))
        rr = np.concatenate(near_r)[j]
        out["in_tube"] = float((d2 <= rr + vs).mean())           # marked voxels that lie in the tube around the analysis' centre-line
    else:
        out["axis_covered"] = np.zeros(len(ax_phys), bool)
        out["in_tube"] = 0.0
    # ---- verdict in words
    pore = out["in_pore"]
    cov = out["covered"]
    if pore is None:
        v = "captured" if cov >= 0.7 else ("partly captured" if cov >= 0.3 else "not captured")
        why = "judged by the centre-line only (the label volumes of the analysis were not saved)"
    else:
        if pore >= 0.8 and cov >= 0.7:
            v, why = "captured", _t(res, "pore space and centre-line of the analysis follow the marked tunnel")
        elif pore >= 0.8:
            v, why = "partly captured", (_t(res, "the marked volume is pore space of the analysis, but no centre-line runs along most of it ")
                                         + ("(the centre-line of the entry passes elsewhere, or the entry has none)" if res.get("mode") == "tunnel"
                                            else "(it is part of a wider pore whose centre-line passes elsewhere)"))
        elif pore >= 0.4 or cov >= 0.4:
            v, why = "partly captured", _t(res, "only part of the marked volume is pore space of the analysis")
        else:
            v, why = "not captured", ""
        if pore < 0.8:
            other = max(((n, f) for n, f in out["classes"].items() if n != pore_name), key=lambda x: x[1], default=("", 0))
            hint = {TUNNEL_NAMES[2]: "the analysis has pore space there, but not as part of a tunnel entry: it lies behind the end of an entry, or its opening "
                                     "is not counted as a joint tunnel (tunnels.csv, column reason)",
                    "bone": "the analysis has bone there: the threshold closes the tunnel, or it is narrower than the scan resolves",
                    "exterior": "the analysis has it outside the bone: an open groove, or an opening wider than closing_radius",
                    "excluded void (film, surface roughness, noise)": "the analysis set it aside as a shallow pit or film (min_pore_depth, min_pore_diameter)",
                    "closed pores": "the analysis has a closed pore there, not connected to the network",
                    "outside the analysed bones": "it lies outside the bones that were analysed",
                    "another bone": "it lies in a bone that was not analysed"}.get(other[0], "")
            why = (why + "; " if why else "") + f"{100 * other[1]:.0f} % of it is '{other[0]}'" + (f" ({hint})" if hint else "")
    if res.get("mode") == "tunnel":
        # Against the joint tunnels the question is whether the marked tunnel IS one of the entries.  A volume marked by
        # hand is rarely the entry itself (it tends to reach into the space behind the channel), so the verdict rests on
        # the overlap with the best entry, seen from either side.
        best = out["found"][0] if out["found"] else None
        share = max(best["marked_inside_entry"], best["entry_inside_marked"]) if best else 0.0
        if best and share >= TUNNEL_CAPTURED:
            v = "captured"
            why = (f"it is entry {best['entry']} of tunnels.csv, a {best['kind']}: {100 * best['entry_inside_marked']:.0f} % of that entry lies in the marked volume, "
                   f"{100 * best['marked_inside_entry']:.0f} % of the marked volume in the entry")
        elif best and share >= TUNNEL_PARTLY:
            v = "partly captured"
            why = (f"it overlaps entry {best['entry']} of tunnels.csv, a {best['kind']}, only in part: {100 * best['entry_inside_marked']:.0f} % of that entry lies in the marked volume, "
                   f"{100 * best['marked_inside_entry']:.0f} % of the marked volume in the entry")
        else:
            v = "not captured"
            why = "no tunnel entry of the analysis lies there" + (f"; {why}" if why and pore is not None and pore < 0.8 else "")
    out["verdict"], out["why"] = v, why
    return out


# ----------------------------------------------------------------------------- figures
def mesh_of(mask, origin, scale, max_side=200):
    """Surface of a mask as (vertices in physical units (z, y, x), faces).  Large boxes are drawn coarser."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    st = int(max(1, np.ceil(max(mask.shape) / max_side)))
    m = np.pad(mask[::st, ::st, ::st].astype(np.float32), 2)
    if m.max() == 0:
        return None
    try:
        v, f, _, _ = marching_cubes(gaussian_filter(m, 0.7), 0.5)
    except (ValueError, RuntimeError):
        return None
    return ((v - 2) * st + np.asarray(origin)) * scale, f


def neighbourhoods(tunnels, margin):
    """Boxes (lo, hi) around the tunnels, in physical units; tunnels whose boxes overlap share one box."""
    boxes = [[t["lo"] - margin, t["hi"] + margin] for t in tunnels]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if np.all(boxes[i][0] <= boxes[j][1]) and np.all(boxes[j][0] <= boxes[i][1]):
                    boxes[i] = [np.minimum(boxes[i][0], boxes[j][0]), np.maximum(boxes[i][1], boxes[j][1])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


def polylines(p, ids, max_points=None):
    """x/y/z arrays (NaN between paths) of the given paths, and the stride used.

    Both ends of every path are always kept, so paths still meet where they
    meet and a connected network stays connected on the screen.  With
    ``max_points`` the paths get fewer points in between; at the limit every
    path is a straight line between its two ends.  No path is left out."""
    ip = p["indptr"]
    ids = np.asarray(ids, int)
    if not len(ids):
        return None, 1
    npts = ip[ids + 1] - ip[ids]
    stride = 1
    if max_points:
        cost = lambda st: int((np.maximum(-(-(npts - 1) // st) + 1, 2) + 1).sum())
        lo, hi = 1, int(max(npts.max() - 1, 1))
        if cost(lo) > max_points:
            while lo < hi:
                mid = (lo + hi) // 2
                if cost(mid) <= max_points:
                    hi = mid
                else:
                    lo = mid + 1
        stride = lo
    parts = []
    for i in ids:
        ii = np.arange(ip[i], ip[i + 1], stride)
        if ii[-1] != ip[i + 1] - 1:
            ii = np.r_[ii, ip[i + 1] - 1]
        parts.append(ii)
    c = p["coords"]
    cat = lambda col: np.concatenate([np.r_[c[ii, col], np.nan] for ii in parts]).astype(np.float32)
    return (cat(0), cat(2), cat(1)), stride                      # the scene shows (z, x, y), like network_3d.html


def box_edges(lo, hi):
    """The twelve edges of a box as one line (x, y, z in scene order, NaN between edges)."""
    z0, y0, x0 = lo
    z1, y1, x1 = hi
    corners = np.array([[z, y, x] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    pts = np.concatenate([np.vstack([corners[a], corners[b], [np.nan] * 3]) for a, b in edges])
    return pts[:, 0], pts[:, 2], pts[:, 1]


def scene(res, tunnels, k, offset, margin, path, context=True, label_name="", context_points=900_000):
    import plotly.graph_objects as go
    vs, unit = res["voxel"], res["unit"]
    fig = go.Figure()
    lo = np.min([t["lo"] for t in tunnels], axis=0) - margin
    hi = np.max([t["hi"] for t in tunnels], axis=0) + margin
    for b in res["bones"]:                                       # bones, for orientation
        if b["surface"] is not None:
            v, f = b["surface"]
            fig.add_trace(go.Mesh3d(x=v[:, 0].astype(np.float32), y=v[:, 2].astype(np.float32), z=v[:, 1].astype(np.float32), i=f[:, 0].astype(np.int32), j=f[:, 1].astype(np.int32), k=f[:, 2].astype(np.int32), color="#9c9c9c", opacity=0.10,
                                    name=f"{b['name']}: bone surface", hoverinfo="skip", showlegend=True))
    # pore space of the analysis near the tunnels (one box per tunnel, or per group of neighbouring tunnels)
    boxes = neighbourhoods(tunnels, margin)
    shown = set()
    for blo, bhi in boxes:
        a_lo = np.maximum(np.floor(blo / vs).astype(int), 0)
        a_hi = np.ceil(bhi / vs).astype(int) + 1
        if res["shape"]:
            a_hi = np.minimum(a_hi, np.array(res["shape"]))
        blk = local_block(res, a_lo, a_hi) if np.all(a_hi > a_lo) else None
        if blk is None:
            continue
        for code, colr, op, nm, vis in ((3, "#4f9be8", 0.16 if res.get("mode") != "tunnel" else 0.45, _t(res, "pore space of the analysis (near the tunnels)"), True),
                                        (1, "#7a7a7a", 0.10, "bone of the analysis (near the tunnels)", "legendonly")):
            m = mesh_of(blk == code, a_lo, vs)
            if m is not None:
                v, f = m
                fig.add_trace(go.Mesh3d(x=v[:, 0].astype(np.float32), y=v[:, 2].astype(np.float32), z=v[:, 1].astype(np.float32), i=f[:, 0].astype(np.int32), j=f[:, 1].astype(np.int32), k=f[:, 2].astype(np.int32),
                                        color=colr, opacity=op, name=nm, legendgroup=nm, hoverinfo="skip", showlegend=nm not in shown, visible=vis))
                shown.add(nm)
    # centre-line of the analysis: the whole pore network of every bone, and on top of it, in a stronger colour
    # and in full detail, the part near the tunnels
    notes = []
    n_all = sum(len(b["points"]["coords"]) for b in res["bones"] if b["points"] is not None)
    for b in res["bones"]:
        p = b["points"]
        if p is None:
            continue
        co = p["coords"]
        if context:
            budget = max(int(context_points * len(co) / max(n_all, 1)), 50_000)
            xyz, stride = polylines(p, np.arange(len(p["indptr"]) - 1), budget)
            if xyz is not None:
                fig.add_trace(go.Scatter3d(x=xyz[0], y=xyz[1], z=xyz[2], mode="lines", line=dict(width=2, color="#8fb4e6"), connectgaps=False,
                                           name=_t(res, f"{b['name']}: whole pore network (centre-line)"), hoverinfo="skip"))
                if stride > 1:
                    notes.append(f"{b['name']}: whole network drawn with every {stride}. point of a path (ends kept, connections exact)")
        near_pt = np.zeros(len(co), bool)
        for blo, bhi in boxes:
            near_pt |= np.all((co >= blo) & (co <= bhi), axis=1)
        near_path = np.unique(p["path"][near_pt])
        xyz, _ = polylines(p, near_path)
        if xyz is not None:
            fig.add_trace(go.Scatter3d(x=xyz[0], y=xyz[1], z=xyz[2], mode="lines", line=dict(width=4, color="#1f5fbf"), connectgaps=False,
                                       name=f"{b['name']}: centre-line near the tunnels (full detail)", hoverinfo="name"))
    for n, (blo, bhi) in enumerate(boxes):                       # where the detail is: a frame around each neighbourhood
        ex, ey, ez = box_edges(blo, bhi)
        fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line=dict(width=3, color="#444444"), connectgaps=False, hoverinfo="skip",
                                   name="frame: region drawn in detail", legendgroup="frame", showlegend=n == 0))
    # the marked tunnels, and the centre-line that runs inside them
    for n, t in enumerate(tunnels):
        colr = TUNNEL_COLOURS[n % len(TUNNEL_COLOURS)]
        vox = t["vox"]
        vlo = vox.min(0)
        mask = np.zeros(tuple(vox.max(0) - vlo + 1), bool)
        mask[tuple((vox - vlo).T)] = True
        m = mesh_of(mask, vlo + np.asarray(offset) + 0.5 - 0.5 * k, vs / k)
        nm = f"marked tunnel {t['tunnel']}: {t['verdict']}"
        if m is not None:
            v, f = m
            fig.add_trace(go.Mesh3d(x=v[:, 0].astype(np.float32), y=v[:, 2].astype(np.float32), z=v[:, 1].astype(np.float32), i=f[:, 0].astype(np.int32), j=f[:, 1].astype(np.int32), k=f[:, 2].astype(np.int32), color=colr, opacity=0.38, name=nm,
                                    showlegend=True, hovertemplate=nm + "<extra></extra>"))
        else:
            ph = ((vox + np.asarray(offset) + 0.5) / k - 0.5) * vs
            fig.add_trace(go.Scatter3d(x=ph[:, 0], y=ph[:, 2], z=ph[:, 1], mode="markers", marker=dict(size=2, color=colr), name=nm))
        ax, cov = t["axis"], t["axis_covered"]
        for sel, sym, lab in ((cov, "circle", "followed by the analysis"), (~cov, "x", "NOT followed by the analysis")):
            if sel.any():
                fig.add_trace(go.Scatter3d(x=ax[sel, 0], y=ax[sel, 2], z=ax[sel, 1], mode="markers", name=f"tunnel {t['tunnel']}: its own centre-line, {lab}",
                                           marker=dict(size=3.2, color=colr if sym == "circle" else "#d62728", symbol=sym, line=dict(width=0)),
                                           hoverinfo="name", visible="legendonly" if sym == "circle" else True))
        for bname, ins in t["inside_points"]:
            p = next(b["points"] for b in res["bones"] if b["name"] == bname)
            co = p["coords"][ins]
            fig.add_trace(go.Scatter3d(x=co[:, 0], y=co[:, 2], z=co[:, 1], mode="markers", marker=dict(size=3.5, color="#111111"),
                                       name=f"tunnel {t['tunnel']}: centre-line of the analysis inside it", hoverinfo="name"))
    # where the tunnels are in the bone: one marker with a label per tunnel; its size is fixed on the screen,
    # so it is seen at any zoom
    cs = np.array([t["centre"] for t in tunnels])
    cols = [TUNNEL_COLOURS[n % len(TUNNEL_COLOURS)] for n in range(len(tunnels))]
    fig.add_trace(go.Scatter3d(x=cs[:, 0], y=cs[:, 2], z=cs[:, 1], mode="markers",
                               marker=dict(size=11, symbol="diamond-open", color=cols, line=dict(width=3, color=cols)),
                               name="position of the marked tunnels", hovertext=[f"tunnel {t['tunnel']}: {t['verdict']}" for t in tunnels], hoverinfo="text"))
    nd = res["nodes"]
    if nd is not None and len(nd) and {"kind", "z", "y", "x"} <= set(nd.columns):
        q = nd[["z", "y", "x"]].to_numpy(float)
        near_nd = np.zeros(len(nd), bool)
        for blo, bhi in boxes:
            near_nd |= np.all((q >= blo) & (q <= bhi), axis=1)
        d = nd[nd.kind.astype(str).str.startswith("end_p").to_numpy() & near_nd]
        if len(d):
            fig.add_trace(go.Scatter3d(x=d.z, y=d.x, z=d.y, mode="markers", marker=dict(size=4, color="#ec4647", symbol="diamond"),
                                       name="openings of the pore network to the outside" + (" (all of them, counted as tunnel or not)" if res.get("mode") == "tunnel" else ""), hoverinfo="name"))

    view = zoom
    # a flag on every tunnel: drawn over everything else, with a line to the tunnel; neighbours get flags on different sides
    side = [(70, -55), (70, 45), (-90, -55), (-90, 45), (0, -85), (0, 75)]
    flags = [dict(x=float(t["centre"][0]), y=float(t["centre"][2]), z=float(t["centre"][1]), text=f"<b>tunnel {t['tunnel']}</b><br>{t['verdict']}",
                  ax=side[n % len(side)][0], ay=side[n % len(side)][1], showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor=cols[n],
                  font=dict(size=13, color="#111111"), bgcolor="rgba(255,255,255,0.9)", bordercolor=cols[n], borderwidth=2, borderpad=3)
             for n, t in enumerate(tunnels)]
    whole = {"scene.xaxis.autorange": True, "scene.yaxis.autorange": True, "scene.zaxis.autorange": True, "scene.aspectmode": "data"}
    buttons = [dict(label="View: whole specimen", method="relayout", args=[whole]),
               dict(label="All marked tunnels", method="relayout", args=[view(lo, hi)])]
    for t in tunnels:
        buttons.append(dict(label=f"Tunnel {t['tunnel']}", method="relayout", args=[view(t["lo"] - 0.6 * margin, t["hi"] + 0.6 * margin)]))
    lines = [f"tunnel {t['tunnel']}: <b>{t['verdict']}</b>"
             + ("" if t["in_pore"] is None else _t(res, f" · {100 * t['in_pore']:.0f} % of it is pore space of the analysis"))
             + f" · centre-line along {100 * t['covered']:.0f} % of it" for t in tunnels]
    lines.append("The flags mark the tunnels; use the buttons to go to a tunnel and back to the whole specimen"
                 + ("" if not notes else " · " + "; ".join(notes)))
    fig.update_layout(
        template="plotly_white", margin=dict(l=0, r=0, t=40 + 17 * (len(lines) + 1), b=0), height=900,
        title=dict(text=_t(res, "Marked tunnels over the pore network of the analysis") + f" — {res['specimen']}"
                   + (f" · {label_name}" if label_name else "") + "<br><sup>" + "<br>".join(lines) + "</sup>", font=dict(size=14), y=0.99, yanchor="top"),
        scene=dict(aspectmode="data", camera=dict(eye=dict(x=0.3, y=-2.0, z=1.0)), annotations=flags,
                   xaxis=dict(title=f"axis 0 / z ({unit})"), yaxis=dict(title=f"axis 2 / x ({unit})"), zaxis=dict(title=f"axis 1 / y ({unit})")),
        legend=dict(x=0.0, y=0.90, bgcolor="rgba(255,255,255,0.75)", font=dict(size=11)),
        updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.0, xanchor="left", yanchor="bottom", buttons=buttons, showactive=True, active=0)])
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)


def sections(res, t, k, offset, margin, path):
    """Three sections through the centre of a tunnel: classes of the analysis, outline of the marked tunnel, centre-line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    vs, unit = res["voxel"], res["unit"]
    a_lo = np.maximum(np.floor((t["lo"] - margin) / vs).astype(int), 0)
    a_hi = np.ceil((t["hi"] + margin) / vs).astype(int) + 1
    if res["shape"]:
        a_hi = np.minimum(a_hi, np.array(res["shape"]))
    blk = local_block(res, a_lo, a_hi)
    if blk is None:
        return None
    look = np.zeros(256, np.uint8)                               # 0 outside, 1 bone, 2 pore network, 3 other void, 4 other bone
    look[1] = 1; look[3] = 2; look[[2, 4, 5, 7]] = 3; look[6] = 4
    img = look[blk]
    cmap = ListedColormap(["#ffffff", "#8c8c8c", "#a9d1f7", "#f3e3a1", "#d9d9d9"])
    # the marked tunnel on the analysed grid (a voxel counts if any of its fine voxels is marked)
    tm = np.zeros(blk.shape, bool)
    ia = (t["vox"] + np.asarray(offset)) // k - a_lo
    ok = np.all((ia >= 0) & (ia < np.array(blk.shape)), axis=1)
    tm[tuple(ia[ok].T)] = True
    c = np.clip(np.round(t["centre"] / vs).astype(int) - a_lo, 0, np.array(blk.shape) - 1)
    pts = np.vstack([b["points"]["coords"] for b in res["bones"] if b["points"] is not None]) / vs - a_lo
    names = ("axis 0 / z", "axis 1 / y", "axis 2 / x")
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    for ax_, normal in zip(axs, (0, 1, 2)):
        rows, cols = [i for i in range(3) if i != normal]
        sl = [slice(None)] * 3
        sl[normal] = c[normal]
        ext = [(a_lo[cols] - 0.5) * vs, (a_lo[cols] + blk.shape[cols] - 0.5) * vs, (a_lo[rows] + blk.shape[rows] - 0.5) * vs, (a_lo[rows] - 0.5) * vs]
        ax_.imshow(img[tuple(sl)], cmap=cmap, vmin=0, vmax=4, interpolation="nearest", extent=ext)
        if tm[tuple(sl)].any():
            ax_.contour(np.linspace(ext[0] + vs / 2, ext[1] - vs / 2, blk.shape[cols]), np.linspace(ext[3] + vs / 2, ext[2] - vs / 2, blk.shape[rows]),
                        tm[tuple(sl)].astype(float), levels=[0.5], colors=["#e8590c"], linewidths=2.0)
        near = np.abs(pts[:, normal] - c[normal]) <= 1.5
        near &= np.all((pts >= 0) & (pts < np.array(blk.shape)), axis=1)
        ax_.plot((pts[near, cols] + a_lo[cols]) * vs, (pts[near, rows] + a_lo[rows]) * vs, ".", color="#111111", ms=3.5)
        ax_.set_xlabel(f"{names[cols]} ({unit})"); ax_.set_ylabel(f"{names[rows]} ({unit})")
        ax_.set_title(f"section at {names[normal]} = {(c[normal] + a_lo[normal]) * vs:.0f} {unit}", fontsize=10, loc="left")
    handles = [Patch(fc="#8c8c8c", label="bone (analysis)"), Patch(fc="#a9d1f7", label=_t(res, "pore network (analysis)")),
               Patch(fc="#f3e3a1", label=_t(res, "other void (analysis): closed, excluded")), Patch(fc="#ffffff", ec="#999999", label="outside the bone"),
               Line2D([], [], color="#e8590c", lw=2, label=f"outline of marked tunnel {t['tunnel']}"),
               Line2D([], [], color="#111111", marker=".", ls="", label=_t(res, "centre-line of the pore network (within 1.5 voxels of the section)"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    pore = "" if t["in_pore"] is None else _t(res, f" · {100 * t['in_pore']:.0f} % of the marked voxels are pore network in the analysis")
    fig.suptitle(f"{res['specimen']} · marked tunnel {t['tunnel']}: {t['verdict']}{pore} · centre-line along {100 * t['covered']:.0f} % of it", fontsize=11, x=0.01, ha="left")
    fig.savefig(str(path), dpi=140)
    plt.close(fig)
    return path


def positions(res, tunnels, path, max_points=250_000):
    """Where the tunnels are in the bones: the whole centre-line of every bone projected on the three planes of the scan."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    unit = res["unit"]
    shades = ["#7f9fc9", "#b9a27a", "#8fb59a", "#b59ab3"]
    names = ("axis 0 / z", "axis 1 / y", "axis 2 / x")
    views = ((0, 1), (0, 2), (2, 1))                             # (horizontal, vertical) axis of each view
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.2), constrained_layout=True)
    handles = []
    ctx = [b for b in res.get("context_bones") or [] if b["points"] is not None]
    for b in ctx:                                                # --mode tunnel: the whole network in grey, to show the bones
        co = b["points"]["coords"]
        c = co[::int(max(1, np.ceil(len(co) / max_points)))]
        for ax_, (h, v) in zip(axs, views):
            ax_.plot(c[:, h], c[:, v], ",", color="#c9c9c9", alpha=0.5, rasterized=True)
    if ctx:
        handles.append(Line2D([], [], color="#c9c9c9", marker="s", ls="", label="whole pore network (for orientation only)"))
    for n, b in enumerate(res["bones"]):
        if b["points"] is None:
            continue
        co = b["points"]["coords"]
        st = int(max(1, np.ceil(len(co) / max_points)))
        c = co[::st]
        for ax_, (h, v) in zip(axs, views):
            ax_.plot(c[:, h], c[:, v], "," if not ctx else ".", ms=3, color=shades[n % len(shades)], alpha=0.5 if not ctx else 0.9, rasterized=True)
        handles.append(Line2D([], [], color=shades[n % len(shades)], marker="s", ls="", label=_t(res, f"{b['name']}: pore network (centre-line)")))
    for n, t in enumerate(tunnels):
        colr = TUNNEL_COLOURS[n % len(TUNNEL_COLOURS)]
        for ax_, (h, v) in zip(axs, views):
            ax_.plot(t["centre"][h], t["centre"][v], "D", ms=11, mfc="none", mec=colr, mew=2.5, zorder=5)
            dx, dy = [(28, 26), (28, -30), (-70, 26), (-70, -30), (-20, 44), (-20, -46)][n % 6]      # neighbours get labels on different sides
            ax_.annotate(f"tunnel {t['tunnel']}", (t["centre"][h], t["centre"][v]), xytext=(dx, dy), textcoords="offset points", fontsize=10, weight="bold",
                         color="#111111", zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=colr, lw=1.2, alpha=0.95),
                         arrowprops=dict(arrowstyle="-", color=colr, lw=1.2))
        handles.append(Line2D([], [], color=colr, marker="D", mfc="none", mew=2.5, ms=9, ls="", label=f"tunnel {t['tunnel']}: {t['verdict']} (in the {t['bone']})"))
    for ax_, (h, v) in zip(axs, views):
        ax_.set_aspect("equal"); ax_.invert_yaxis()
        ax_.set_xlabel(f"{names[h]} ({unit})"); ax_.set_ylabel(f"{names[v]} ({unit})")
        ax_.set_title(f"seen along {names[3 - h - v]}", fontsize=10, loc="left")
        for sp in ("top", "right"):
            ax_.spines[sp].set_visible(False)
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 4), frameon=False, fontsize=9)
    fig.suptitle(f"{res['specimen']} · where the marked tunnels lie in the bones", fontsize=11, x=0.01, ha="left")
    fig.savefig(str(path), dpi=140)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- main
REPORT_CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#191919;background:#f6f6f4;margin:0}
main{max-width:1180px;margin:0 auto;padding:22px 28px 60px;background:#fff}
h1{font-size:23px;margin:6px 0 4px} h2{font-size:18px;margin:30px 0 8px;border-bottom:1px solid #e3e3e3;padding-bottom:4px} h3{font-size:15px;margin:18px 0 6px}
.sub{color:#666;font-size:13px;margin-bottom:8px} p,li{font-size:14px;line-height:1.5} li{margin:5px 0}
table{border-collapse:collapse;font-size:13px;margin:8px 0} th,td{border-bottom:1px solid #e6e6e6;padding:5px 10px;text-align:left;vertical-align:top}
th{background:#f3f3f1;font-weight:600} td.n{text-align:right;font-variant-numeric:tabular-nums}
.key{background:#fff;border:1px solid #e3e3e3;border-left:4px solid #257de0;padding:8px 16px;margin:10px 0}
.note{background:#fff7e0;border-left:3px solid #f2a600;padding:8px 12px;margin:10px 0;font-size:13px}
.btn{display:inline-block;background:#257de0;color:#fff;text-decoration:none;padding:8px 16px;border-radius:5px;font-size:14px;margin:6px 8px 6px 0}
.v{font-weight:700;padding:1px 7px;border-radius:4px;color:#fff;white-space:nowrap} .captured{background:#1a7f37} .partly{background:#b47d00} .not{background:#b42318}
img{max-width:100%;border:1px solid #e3e3e3;margin:6px 0} .scroll{overflow-x:auto} code{background:#f3f3f1;padding:1px 4px;border-radius:3px}
"""


def _esc(x):
    import html
    return html.escape(str(x))


def _badge(verdict):
    cls = "captured" if verdict == "captured" else "partly" if verdict.startswith("partly") else "not"
    return f"<span class='v {cls}'>{_esc(verdict)}</span>"


def _html_table(header, rows, numeric=()):
    """A plain table; ``numeric``: indices of right-aligned columns."""
    h = "<div class='scroll'><table><thead><tr>" + "".join(f"<th>{_esc(c)}</th>" for c in header) + "</tr></thead><tbody>"
    for r in rows:
        h += "<tr>" + "".join(f"<td{' class=n' if n in numeric else ''}>{c}</td>" for n, c in enumerate(r)) + "</tr>"
    return h + "</tbody></table></div>"


def _page(title, sub, body):
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_esc(title)}</title><style>{REPORT_CSS}</style></head><body><main>"
            f"<h1>{_esc(title)}</h1><div class='sub'>{sub}</div>" + "\n".join(body) + "</main></body></html>")


def write_report(res, tunnels, figs, out, a, k, shape, notes):
    """report.html of one comparison: verdicts, numbers, figures and the link to the 3D overlay."""
    import datetime
    u = res["unit"]
    tun = res.get("mode") == "tunnel"
    what = "the joint tunnels of the analysis" if tun else "the whole pore network of the analysis"
    br = res["branches"]
    title = f"Marked tunnels against {what} — {res['specimen']}"
    sub = (f"label volume <code>{_esc(Path(a.labels).name)}</code> ({' × '.join(str(v) for v in shape)} voxels, {len(tunnels)} marked tunnel{'s' if len(tunnels) != 1 else ''}) · "
           f"analysis: BoneCanalNet {_esc(res['version'])}, {' × '.join(str(v) for v in res['shape'])} voxels of {res['voxel']:g} {_esc(u)}"
           + (f" · {k} label voxels per analysed voxel" if k > 1 else " · same grid") + f" · lengths in {_esc(u)} · {datetime.date.today().isoformat()}")
    h = []
    # ---- 1. key findings
    items = [f"<b>Marked tunnel {t['tunnel']}</b> ({_esc(t['bone'])}): {_badge(t['verdict'])}" + (f" – {_esc(t['why'])}" if t["why"] else "") for t in tunnels]
    n_cap = sum(t["verdict"] == "captured" for t in tunnels)
    h.append("<h2>1 · Result</h2><div class='key'><p>" + f"{n_cap} of {len(tunnels)} marked tunnel{'s' if len(tunnels) != 1 else ''} captured by {what}.</p><ul>"
             + "".join(f"<li>{x}</li>" for x in items) + "</ul></div>")
    for n in notes:
        h.append(f"<div class='note'>{_esc(n)}</div>")
    h.append("<p><a class='btn' href='tunnel_overlay_3d.html'>Open the 3D view</a> the marked tunnels drawn over " + ("the tunnel entries and their centre-line" if tun else "the pore network")
             + " of the analysis: rotate, zoom, go to each tunnel with the buttons, switch parts on and off in the legend (<code>tunnel_overlay_3d.html</code>).</p>")
    # ---- 2. numbers
    pore_col = "share that is a tunnel entry" if tun else "share that is pore network"
    head = ["marked tunnel", "verdict", "bone", f"length ({u})", f"width ({u})", pore_col, f"centre-line of the analysis inside ({u})", "its own axis followed by a centre-line"]
    rows = []
    for t in tunnels:
        rows.append([t["tunnel"], _badge(t["verdict"]), _esc(t["bone"]), f"{t['length']:.0f}", f"{t['width']:.0f}", "–" if t["in_pore"] is None else f"{100 * t['in_pore']:.0f} %",
                     f"{t['length_inside']:.0f}", f"{100 * t['covered']:.0f} %"])
    if tun:
        head += ["entry of tunnels.csv", "kind", f"entry: width × length ({u})", "marked volume inside the entry", "entry inside the marked volume", "Dice"]
        for r, t in zip(rows, tunnels):
            f_ = t["found"][0] if t["found"] else None
            r += ([f_["entry"], _esc(f_["kind"]), f"{f_['width']:.0f} × {f_['length']:.0f}", f"{100 * f_['marked_inside_entry']:.0f} %", f"{100 * f_['entry_inside_marked']:.0f} %", f"{f_['dice']:.2f}"]
                  if f_ else ["none", "", "", "0 %", "0 %", "0.00"])
    h.append("<h2>2 · In numbers</h2>" + _html_table(head, rows, numeric=(3, 4, 5, 6, 7, 10, 11, 12, 13)) + "<p class='sub'>The same numbers, and more, are in <code>tunnel_summary.csv</code>.</p>")
    # ---- 3. where
    if figs.get("positions"):
        h.append(f"<h2>3 · Where the marked tunnels lie</h2><img src='{_esc(Path(figs['positions']).name)}' alt='positions'>")
    # ---- 4. each tunnel
    h.append("<h2>4 · Each marked tunnel</h2>")
    for t in tunnels:
        h.append(f"<h3>Marked tunnel {t['tunnel']} &nbsp; {_badge(t['verdict'])}</h3>")
        if t["why"]:
            h.append(f"<p>{_esc(t['why'][:1].upper() + t['why'][1:])}.</p>")
        lines = [("As marked", f"{t['voxels']:,} voxels, about {t['length']:.0f} {_esc(u)} long and {t['width']:.0f} {_esc(u)} wide, in the {_esc(t['bone'])}; centre (z, y, x) = "
                               + ", ".join(f"{v:.0f}" for v in t["centre"]) + f" {_esc(u)}")]
        if t["classes"] is not None:
            lines.append(("What the analysis has at the marked voxels", ", ".join(f"{_esc(n)} {100 * f:.0f} %" for n, f in sorted(t["classes"].items(), key=lambda x: -x[1]))))
        if tun:
            if t["found"]:
                lines.append(("Tunnel entries it coincides with", _html_table(
                    ["entry of tunnels.csv", "kind", f"width ({u})", f"length ({u})", "marked volume inside the entry", "entry inside the marked volume", "Dice"],
                    [[f_["entry"], _esc(f_["kind"]), f"{f_['width']:.0f}", f"{f_['length']:.0f}", f"{100 * f_['marked_inside_entry']:.0f} %", f"{100 * f_['entry_inside_marked']:.0f} %",
                      f"{f_['dice']:.2f}"] for f_ in t["found"][:6]], numeric=(2, 3, 4, 5, 6))))
            else:
                lines.append(("Tunnel entries it coincides with", "none" + ("" if not t.get("nearest") else
                              f"; the nearest counted entry is number {t['nearest'][0]}, its opening {t['nearest'][1]:.0f} {_esc(u)} from the centre of the marked volume")))
        lines.append((f"Centre-line of {'the tunnel entries' if tun else 'the analysis'} inside it",
                      f"{t['length_inside']:.0f} {_esc(u)} ({t['length_branches']:.0f} {_esc(u)} on {t['n_branches']} branch{'es' if t['n_branches'] != 1 else ''}, the rest on links inside junctions)"
                      + ("" if not np.isfinite(t["diameter_analysis"]) else f"; pore diameter measured there: {t['diameter_analysis']:.0f} {_esc(u)}")))
        lines.append(("Along the marked tunnel's own centre-line", f"the analysis has a centre-line for {100 * t['covered']:.0f} % of it; {100 * t['in_tube']:.0f} % of the marked voxels lie "
                                                                   "within the pore radius of a centre-line"))
        top = sorted(t["branches"], key=lambda r: -r["length_inside"])[:5]
        if top:
            txt = []
            for r in top:
                extra = ""
                if br is not None and {"bone", "branch"} <= set(br.columns):
                    q = br[(br.bone == r["bone"]) & (br.branch == r["branch"])]
                    if len(q):
                        q = q.iloc[0]
                        extra = f", whole branch {q.length:.0f} {u} long, {q.diameter:.0f} {u} wide" + (f", component {int(q.network_component)}" if "network_component" in q else "")
                txt.append(f"{r['bone']} #{r['branch']} ({r['length_inside']:.0f} {u} inside{extra})")
            lines.append(("Branches of branches.csv running through it", _esc("; ".join(txt))))
        h.append("<table>" + "".join(f"<tr><th>{_esc(a_)}</th><td>{b_}</td></tr>" for a_, b_ in lines) + "</table>")
        f = figs.get(("sections", t["tunnel"]))
        if f:
            h.append(f"<p class='sub'>Three sections through the marked tunnel: what the analysis took for bone and for {'tunnel entry' if tun else 'pore'}, the outline of the marked tunnel, "
                     f"the centre-line.</p><img src='{_esc(Path(f).name)}' alt='sections of tunnel {t['tunnel']}'>")
    # ---- 5. how to read
    if tun:
        rule = (f"<li><b>Compared with:</b> the entries of the joint tunnels and blind tunnels of the analysis{' and its windows' if a.windows else ''} "
                f"({_esc(', '.join(res.get('entry_files', [])))} in <code>joint_tunnels/</code>) and the centre-line inside them. All other pore space counts as "
                "“pore space outside the tunnel entries”.</li>"
                f"<li><b>Captured:</b> at least {100 * TUNNEL_CAPTURED:.0f} % of the best entry lies in the marked volume, or at least {100 * TUNNEL_CAPTURED:.0f} % of the marked volume lies in that "
                f"entry. <b>Partly captured:</b> from {100 * TUNNEL_PARTLY:.0f} %. A volume marked by hand is rarely the entry itself (it tends to reach into the space behind the channel), "
                "so the overlap is judged from either side.</li>"
                "<li><b>Dice:</b> twice the common volume divided by the sum of the two volumes (1 = identical, 0 = no overlap), on the grid of the analysis.</li>")
    else:
        rule = ("<li><b>Compared with:</b> the whole pore network of the analysis: its pore space (label volumes) and its centre-line.</li>"
                "<li><b>Captured:</b> at least 80 % of the marked voxels are pore network, and the analysis has a centre-line along at least 70 % of the marked tunnel's own centre-line. "
                "<b>Partly captured:</b> the marked volume is pore network but no centre-line follows it (it is part of a wider pore), or only part of it is pore network.</li>")
    h.append("<h2>5 · How to read this</h2><ul>" + rule
             + f"<li><b>Grids:</b> the label volume has the shape of the analysed scan{f' times {k}' if k > 1 else ''}; a marked voxel is compared with the analysed voxel that holds it"
             + (f", shifted by {tuple(int(v) for v in a.offset)}" if any(a.offset) else "") + ".</li>"
               f"<li><b>Centre-line inside a marked tunnel:</b> points of the centre-line within {a.tolerance:g} analysed voxel{'s' if a.tolerance != 1 else ''} of it.</li>"
               "<li>Nothing in the result folder of the specimen was changed, and nothing was analysed again.</li></ul>")
    path = out / "report.html"
    path.write_text(_page(title, sub, h), encoding="utf-8")
    return path


def write_index(res, done, base, a):
    """--mode both: one page above the two comparisons."""
    rows = []
    for tn, tt in zip(done["network"], done["tunnel"]):
        f_ = tt["found"][0] if tt["found"] else None
        rows.append([tn["tunnel"], _esc(tn["bone"]), _badge(tn["verdict"]), _badge(tt["verdict"]),
                     f"entry {f_['entry']} ({_esc(f_['kind'])}), Dice {f_['dice']:.2f}" if f_ else "no tunnel entry there"])
    h = ["<h2>Both comparisons</h2>" + _html_table(["marked tunnel", "bone", "against the whole pore network", "against the joint tunnels", "joint tunnel it coincides with"], rows),
         "<p><a class='btn' href='network/report.html'>Report: whole pore network</a><a class='btn' href='tunnel/report.html'>Report: joint tunnels</a></p>",
         "<p>3D views: <a href='network/tunnel_overlay_3d.html'>over the whole pore network</a> · <a href='tunnel/tunnel_overlay_3d.html'>over the joint tunnels</a></p>",
         "<p class='sub'>The two verdicts answer different questions. Against the whole network: is the marked volume pore space of the analysis, with a centre-line along it? "
         "Against the joint tunnels: is it one of the tunnel entries that the analysis counts at the joint? A marked tunnel can be a counted joint tunnel and still be only "
         "“partly captured” by the whole network, when it is the mouth of a wider pore whose centre-line passes elsewhere.</p>"]
    path = base / "report.html"
    path.write_text(_page(f"Marked tunnels against the analysis — {res['specimen']}", f"label volume <code>{_esc(Path(a.labels).name)}</code> · two comparisons", h), encoding="utf-8")
    return path


def compare(res, C, V, k, a, out, shape):
    """One comparison (the whole pore network, or the joint tunnels only): report.html, numbers, figures and the 3D overlay in ``out``."""
    import pandas as pd
    margin = a.margin if a.margin else 40 * res["voxel"]
    tunnels = []
    for lab in np.unique(V):
        t = examine(lab, C[V == lab], res, k, a.offset, a.tolerance)
        t["vox"] = C[V == lab]
        tunnels.append(t)
    out.mkdir(parents=True, exist_ok=True)
    u = res["unit"]
    tun = res.get("mode") == "tunnel"
    rows = []
    for t in tunnels:
        top = sorted(t["branches"], key=lambda r: -r["length_inside"])[:5]
        rows.append({"specimen": res["specimen"], "tunnel": t["tunnel"], "verdict": t["verdict"], "reason": t["why"], "bone": t["bone"], "marked_voxels": t["voxels"],
                     "length": t["length"], "width": t["width"], "centre_z": t["centre"][0], "centre_y": t["centre"][1], "centre_x": t["centre"][2],
                     "compared_with": "joint tunnels" if tun else "whole pore network",
                     ("share_tunnel_entries" if tun else "share_pore_network"): t["in_pore"],
                     **{f"share_{n.split(' (')[0].replace(' ', '_')}": f for n, f in (t["classes"] or {}).items() if n != t["pore_name"]},
                     **({} if not tun else {
                         "found_entry": t["found"][0]["entry"] if t["found"] else 0, "found_kind": t["found"][0]["kind"] if t["found"] else "",
                         "marked_inside_entry": t["found"][0]["marked_inside_entry"] if t["found"] else 0.0,
                         "entry_inside_marked": t["found"][0]["entry_inside_marked"] if t["found"] else 0.0, "dice": t["found"][0]["dice"] if t["found"] else 0.0,
                         "entry_width": t["found"][0]["width"] if t["found"] else np.nan, "entry_length": t["found"][0]["length"] if t["found"] else np.nan,
                         "all_entries": " ".join(f"{f_['entry']}({100 * f_['marked_inside_entry']:.0f}%)" for f_ in t["found"])}),
                     "centreline_inside": t["length_inside"], "centreline_inside_on_branches": t["length_branches"], "n_branches_inside": t["n_branches"],
                     "pore_diameter_by_analysis": t["diameter_analysis"], "share_of_tunnel_axis_with_centreline": t["covered"],
                     "share_marked_voxels_within_pore_radius": t["in_tube"], "median_distance_to_centreline": t["dist_median"],
                     "branches": " ".join(f"{r['bone']}#{r['branch']}" for r in top), "unit": u})
    pd.DataFrame(rows).to_csv(out / "tunnel_summary.csv", index=False)
    notes = []
    away = [t for t in tunnels if t["classes"] is not None
            and t["classes"].get("exterior", 0) + t["classes"].get("outside the analysed bones", 0) > 0.5]
    if away and len(away) == len(tunnels):
        notes.append("Every marked tunnel lies mostly outside the bone of the analysis. If that is unexpected, look at the section figures: the label volume may be flipped or have "
                     "swapped axes relative to the scan (it must be stored exactly like the scan), or it belongs to another scan.")
    if all(b["labels"] is None for b in res["bones"]):
        notes.append("The analysis did not save its label volumes (save_labels: false): this comparison uses the centre-line only.")
    if not tun and str((res["meta"].get("config") or {}).get("analysis", "full")).lower() == "joint_tunnels":
        notes.append("This specimen was analysed with `analysis: joint_tunnels`: its stored network is the network of the joint tunnels. This comparison therefore uses the whole "
                     "pore SPACE, but only that centre-line. For the whole network use the result folder of a full analysis.")
    figs = {}
    for t in tunnels:
        try:
            f = sections(res, t, k, a.offset, margin, out / f"tunnel_{t['tunnel']}_sections.png")
            if f:
                figs[("sections", t["tunnel"])] = f
        except Exception as e:                                   # a figure must not stop the comparison
            notes.append(f"The sections of marked tunnel {t['tunnel']} could not be drawn: {e}")
    try:
        figs["positions"] = positions(res, tunnels, out / "tunnel_positions.png")
    except Exception as e:
        notes.append(f"The overview of the positions could not be drawn: {e}")
    scene(res, tunnels, k, a.offset, margin, out / "tunnel_overlay_3d.html", context=not a.no_context, label_name=Path(a.labels).name,
          context_points=a.network_points)
    rep = write_report(res, tunnels, figs, out, a, k, shape, notes)
    say("  " + "; ".join(f"marked tunnel {t['tunnel']}: {t['verdict']}" for t in tunnels))
    say(f"  report     -> {rep}")
    say(f"  3D overlay -> {out / 'tunnel_overlay_3d.html'}")
    return tunnels


def main(argv=None):
    ap = argparse.ArgumentParser(description="Draw hand-marked tunnels over the pore network found by BoneCanalNet and report whether they coincide.")
    ap.add_argument("labels", help="label volume of the marked tunnels (TIFF or .npy; 0 = nothing, 1, 2, ... = tunnels)")
    ap.add_argument("results", help="result folder of the specimen (holds run.json)")
    ap.add_argument("--mode", choices=["network", "tunnel", "both"], default="network",
                    help="what the marked tunnels are compared with. network (default): the whole pore network of the analysis | tunnel: only the joint "
                         "tunnels (their entries and the centre-line inside them; needs <results>/joint_tunnels) | both: both, in the sub-folders "
                         "network/ and tunnel/ of the output folder")
    ap.add_argument("--windows", action="store_true", help="--mode tunnel: count the windows (holes shorter than wide) among the tunnel entries as well")
    ap.add_argument("-o", "--out", help="output folder (default: <results>/tunnel_check). --mode tunnel writes to its sub-folder tunnel/, "
                                        "--mode both to network/ and tunnel/")
    ap.add_argument("--margin", type=float, help="how far around the tunnels the network is drawn in detail, in the unit of the results (default: 40 analysed voxels)")
    ap.add_argument("--tolerance", type=float, default=1.0, help="a centre-line point counts as inside a tunnel up to this many analysed voxels from it (default 1)")
    ap.add_argument("--offset", type=int, nargs=3, default=(0, 0, 0), metavar=("Z", "Y", "X"),
                    help="position of the first voxel of the label volume in the scan, if the labels were drawn on a cropped copy")
    ap.add_argument("--factor", type=int, help="voxels of the label volume per analysed voxel (default: found from the shapes)")
    ap.add_argument("--no-context", action="store_true", help="do not draw the whole pore network, only the part near the tunnels (smaller file)")
    ap.add_argument("--network-points", type=int, default=900_000,
                    help="points used for the whole pore network in the 3D file (default 900000). Fewer: smaller, faster file; paths become "
                         "straighter, never disconnected")
    a = ap.parse_args(argv)

    res = read_results(a.results)
    say(f"specimen {res['specimen']} (BoneCanalNet {res['version']}): analysed volume {res['shape']} voxels of {res['voxel']:g} {res['unit']}; bones: "
        + ", ".join(b["name"] for b in res["bones"]))
    say(f"reading {a.labels} ...")
    C, V, shape = read_labels(a.labels)
    k = grid_factor(shape, res, a.factor, a.offset)
    say(f"label volume {shape} voxels, {len(C):,} marked, labels {sorted(int(v) for v in np.unique(V))}; "
        + (f"{k} label voxels per analysed voxel" if k > 1 else "same grid as the analysis"))
    base = Path(a.out) if a.out else Path(a.results) / "tunnel_check"
    done = {}
    if a.mode in ("network", "both"):
        out = base / "network" if a.mode == "both" else base
        say("against the whole pore network of the analysis ...")
        done["network"] = compare(res, C, V, k, a, out, shape)
    if a.mode in ("tunnel", "both"):
        view = tunnel_results(res, windows=a.windows)
        n_ent = len(np.unique(view["entry_id"]))
        say(f"against the joint tunnels of the analysis only ({n_ent} entries from {', '.join(view['entry_files'])}) ...")
        if all(b["labels"] is None for b in view["bones"]):
            sys.exit("--mode tunnel needs the label volumes of the analysis (save_labels: true).")
        done["tunnel"] = compare(view, C, V, k, a, base / "tunnel", shape)
    if len(done) == 2:
        say(f"both comparisons -> {write_index(res, done, base, a)}")
    return done if a.mode == "both" else next(iter(done.values()))


if __name__ == "__main__":
    main()
