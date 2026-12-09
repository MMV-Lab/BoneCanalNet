"""Channels that enter a bone through its surface at the joint ("joint tunnels").

This is an *additional* analysis.  It reads the results of a finished specimen
(the compartment labels, the centre-line, the bone surfaces) and changes
nothing in them: the analysis of the whole pore network stays as it is.

The question.  Where does the pore system of a bone open onto its surface in
the joint, and what does each of these entries look like?  Only the entry is
of interest: the channel from the surface through the bone wall, up to the
point where it opens into the wider pore space behind it.

Definitions (METHODS.md, section 9; every number is a setting)

joint region      the part of a bone within ``tunnel_region_length`` of its
                  joint end, measured along the long axis of the bone (the
                  same distance that the regional maps use).  One length per
                  bone: the epiphysis of the femur is longer than that of the
                  tibia.
opening           a patch of pore-network voxels that touch the exterior, as
                  in the main analysis (``skeleton.find_mouths``).
entry             the pore space is followed inward from the opening, shell
                  by shell of equal distance *through the pore space*
                  (geodesic distance).  The number of voxels of a shell is the
                  cross-section of the pore space at that depth.  A channel
                  shows as a stretch of nearly constant cross-section; where
                  it opens into a marrow space the cross-section grows
                  quickly.  The entry ends at the last shell whose
                  cross-section is at most ``tunnel_end_factor`` (2) times the
                  narrowest one, provided the cross-section goes on to reach
                  ``tunnel_widening_factor`` (4) times the narrowest one: only
                  then has the channel demonstrably opened into something
                  wider.
kinds             *through*: the channel opens into a wider space (this is a
                  tunnel).  *blind*: it ends in bone.  *continues*: it runs on
                  as a narrow channel for more than ``tunnel_max_length``.
                  *surface channel*: it leads to another opening without ever
                  widening (a groove under the envelope).  *wide opening*:
                  wider than the envelope can seal reliably; not followed.
tunnel / window   a *through* entry is a *tunnel* (channel) if it is at least
                  ``tunnel_min_aspect`` (1) times as long as it is wide at its
                  narrowest point: it travels through bone.  A shorter one is
                  a *window*: a hole in a wall that is thinner than the hole
                  is wide.  Both perforate the bone; they are counted
                  separately.
joint tunnel      a tunnel in the joint region whose narrowest cross-section
                  is at least ``tunnel_min_diameter`` wide (what the scan
                  resolves).  Joint tunnels and joint windows are counted and
                  labelled; every other opening is still listed in the table,
                  with the reason.

The method uses the voxels of the pore space, not the skeleton, so it does not
depend on the pruning and merging rules of the centre-line.  The centre-line of
the main analysis is reported for each tunnel as a second, independent
description (length, branches, pore diameter by local thickness).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import Config
from .regions import sector_index, sector_labels
from .segment import BONE, CANAL, EXTERIOR

log = logging.getLogger("bonecanalnet")

KINDS = ["through", "blind", "continues", "surface channel", "wide opening"]
FOLDER = "joint_tunnels"
_NB = np.ones((3, 3, 3), bool)


# ----------------------------------------------------------------------------- settings
def settings_from(cfg: Config, **over) -> dict:
    """The settings of the tunnel analysis, in voxels of the analysed grid where they are lengths.
    ``over``: values that replace those of the configuration (same names, without the ``tunnel_`` prefix)."""
    get = lambda k, d=None: over.get(k) if over.get(k) is not None else getattr(cfg, "tunnel_" + k, d)
    region = get("region_length")
    if region is None:
        raise ValueError(
            "The joint region is not defined. Set `tunnel_region_length` in the settings file: the distance from the joint end of a bone "
            "up to which its surface counts as joint, one number for all bones or one per bone, e.g.\n"
            "    tunnel_region_length: {femur: 1200, tibia: 600}      # in the unit of voxel_size\n"
            "On the command line: --region-length femur=1200 tibia=600")
    if not isinstance(region, dict):
        region = {"default": region}
    max_len = get("max_length")
    s = {"region_length": {str(k): float(cfg.vox(v)) for k, v in region.items()},
         "max_length": float(cfg.vox(max_len)) if max_len is not None else 4.0 * float(cfg.vox(cfg.closing_radius)),
         "end_factor": float(get("end_factor", 2.0)), "widening_factor": float(get("widening_factor", 4.0)),
         "min_diameter": float(cfg.vox(get("min_diameter") if get("min_diameter") is not None else cfg.min_pore_diameter)),
         "min_aspect": float(get("min_aspect", 1.0)),
         "include_blind": bool(get("include_blind", True)),
         "min_opening": float(cfg.vox(cfg.min_opening_size)) ** 2,
         "max_opening_diameter": 4.0 * float(cfg.vox(cfg.closing_radius)),
         "margin": float(get("region_margin", 0.2))}
    if not s["widening_factor"] > s["end_factor"] >= 1.0:
        raise ValueError("tunnel_widening_factor must be larger than tunnel_end_factor, and tunnel_end_factor at least 1")
    return s


def describe_settings(s, vs, unit):
    """The settings in physical units, for tables and reports."""
    return {"region_length": {k: v * vs for k, v in s["region_length"].items()}, "max_length": s["max_length"] * vs,
            "end_factor": s["end_factor"], "widening_factor": s["widening_factor"], "min_diameter": s["min_diameter"] * vs, "min_aspect": s["min_aspect"],
            "include_blind": bool(s["include_blind"]), "region_margin": s["margin"], "unit": unit}


# ----------------------------------------------------------------------------- reading a finished analysis
def load_specimen(folder):
    """What the tunnel analysis needs from the folder of an analysed specimen."""
    import tifffile
    folder = Path(folder)
    if not (folder / "run.json").exists():
        raise FileNotFoundError(f"{folder} is not the result folder of a specimen (no run.json)")
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    cfg = Config.from_dict(meta["config"])
    sp = {"folder": folder, "meta": meta, "cfg": cfg, "unit": cfg.unit, "specimen": meta.get("specimen") or folder.name,
          "shape": tuple(meta["shape"]), "bones": []}
    for q in meta.get("qc") or []:
        name = q["bone"]
        b = {"name": name, "bbox": np.array(q["bbox"], int), "frame": q.get("frame") or {}, "labels": folder / "labels" / f"{name}_compartments.tif"}
        if not b["labels"].exists() and (folder / "labels" / f"{name}_compartments_whole_pore_space.tif").exists():
            b["labels"] = folder / "labels" / f"{name}_compartments_whole_pore_space.tif"       # analysis: joint_tunnels keeps the labels before the restriction here
        if not b["labels"].exists():
            raise FileNotFoundError(
                f"{b['labels']} is missing. The tunnel analysis needs the compartment labels of the main analysis: "
                "analyse the specimen with `save_labels: true`.")
        with tifffile.TiffFile(str(b["labels"])) as t:
            shp = tuple(t.series[0].shape)
        if shp != tuple(int(e - a) for a, e in b["bbox"]):
            raise ValueError(f"{b['labels'].name}: shape {shp} does not match the bounding box of the bone in run.json")
        f = folder / "network" / f"{name}_surface_regions.npz"
        b["surface"] = {k: np.asarray(v) for k, v in np.load(f).items()} if f.exists() else None
        f = folder / "network" / f"{name}_skeleton_points.npz"
        b["points"] = {k: np.asarray(v) for k, v in np.load(f).items()} if f.exists() else None
        sp["bones"].append(b)
    # voxel size of the analysed grid in result units: every stored coordinate is a whole multiple of it
    vs = float(cfg.voxel_size)
    cs = [np.unique(b["points"]["coords"][:, 0]) for b in sp["bones"] if b["points"] is not None and len(b["points"]["coords"])]
    if cs:
        c = np.unique(np.concatenate(cs).astype(np.float64))
        d = np.diff(c)
        seen = float(np.min(d[d > 1e-6 * max(float(c.max()), 1.0)]))
        cands = [vs, vs * int(getattr(cfg, "downsample", 1) or 1), vs / int(getattr(cfg, "downsample", 1) or 1)]
        near = min(cands, key=lambda v: abs(v - seen))
        vs = near if abs(near - seen) < 0.01 * seen else seen
    sp["voxel"] = vs
    cfg.voxel_size = vs                                           # lengths given in physical units convert with the analysed voxel
    for name, key in (("branches", "branches.csv"), ("nodes", "nodes.csv")):
        f = folder / "tables" / key
        sp[name] = pd.read_csv(f) if f.exists() else None
    return sp


class JointAxis:
    """Distance from the joint end of a bone for any point, as the main analysis defines it
    (``BoneFrame.joint_distance``): the position along the long axis, counted from the joint-side end.
    The axis is in run.json; the position of the end is recovered from the stored surface, whose vertices carry that distance."""

    def __init__(self, bone, vs):
        f, sf = bone["frame"], bone["surface"]
        if sf is None or "long_axis" not in f:
            raise ValueError(f"{bone['name']}: the surface with joint distances (network/{bone['name']}_surface_regions.npz) or the bone axis is missing")
        self.e1 = np.asarray(f["long_axis"], float)
        self.origin = np.asarray(f["origin"], float)
        self.sign = 1 if int(f.get("joint_sign", 1)) > 0 else -1
        self.quality = str(f.get("frame_quality", ""))
        v = np.asarray(sf["verts"], float) / vs
        jd = np.asarray(sf["joint_distance"], float) / vs
        inner = (jd > jd.min() + 1) & (jd < jd.max() - 1)            # vertices beyond the ends of the axis are clipped to it
        s = (v[inner] - self.origin) @ self.e1
        ends = s + jd[inner] if self.sign > 0 else s - jd[inner]
        self.end = float(np.median(ends))
        self.residual = float(np.percentile(np.abs(ends - self.end), 95))
        if self.residual > 1.5:
            raise ValueError(f"{bone['name']}: the joint distance of the stored surface cannot be reproduced from the bone axis "
                             f"(off by {self.residual:.1f} voxels); the result folder is incomplete or from another analysis")

    def distance(self, pts):
        """Distance (voxels) of points (global voxel coordinates of the analysed grid) from the joint end; never negative."""
        s = (np.asarray(pts, float) - self.origin) @ self.e1
        return np.maximum((self.end - s) if self.sign > 0 else (s - self.end), 0.0)


def region_area(surface, limit, vs):
    """Area of the outer surface of a bone within ``limit`` (voxels) of its joint end, in result units squared."""
    v, f = np.asarray(surface["verts"], float), np.asarray(surface["faces"], int)
    tri = v[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    jd = np.asarray(surface["joint_distance"], float)[f].mean(1)
    return float(area[jd <= limit * vs].sum())


# ----------------------------------------------------------------------------- following one opening
def front_profile(pore, seeds, reach, box=None):
    """Geodesic distance (voxels, through ``pore``) from the voxels ``seeds`` and the size of each distance shell.

    ``pore``: a boolean volume, or the compartment labels of the main analysis.  Returns (g, lo, A): the distance in a
    box that starts at ``lo`` (inf outside the pore space and where it was not reached), and A[k] = number of pore
    voxels at distance k <= g < k + 1, valid for k < reach.  ``box`` (lo, hi): a box known to hold everything within
    ``reach``; without it the box is the opening plus ``reach`` in every direction."""
    from skimage.graph import MCP_Geometric
    reach = int(reach)
    if box is None:
        lo = np.maximum(seeds.min(0) - reach - 2, 0)
        hi = np.minimum(seeds.max(0) + reach + 3, pore.shape)
    else:
        lo, hi = np.maximum(np.asarray(box[0]), 0), np.minimum(np.asarray(box[1]), pore.shape)
    P = pore[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if P.dtype != bool:                                               # compartment labels: the pore network is one of the classes
        P = P == CANAL
    m = MCP_Geometric(np.where(P, 1.0, np.inf), fully_connected=True)   # steps to the 26 neighbours cost 1, sqrt 2 or sqrt 3
    g, _ = m.find_costs([tuple(int(v) for v in p) for p in (seeds - lo)])
    g = np.where(P, g, np.inf)
    fin = g[np.isfinite(g)]
    A = np.bincount(np.floor(fin).astype(np.int64), minlength=reach + 1)[:reach].astype(float)
    return g, lo, A


def smooth3(A):
    """Median of each shell and its two neighbours: a single ragged shell does not decide anything."""
    A = np.asarray(A, float)
    if len(A) < 3:
        return A.copy()
    p = np.r_[A[0], A, A[-1]]
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]]), axis=0)


def entry_end(A, end_factor=2.0, widening_factor=4.0, floor_area=7.0, complete=False):
    """Where the entry of a channel ends, from the cross-section A[k] of the pore space at depth k (voxels).

    Going inward, the narrowest cross-section so far is the *throat*.  The channel has opened into a wider space once
    the cross-section reaches ``widening_factor`` times the throat on two shells in a row; the entry then ends at the
    last shell before that whose cross-section is at most ``end_factor`` times the throat.  A throat below
    ``floor_area`` (the smallest cross-section the scan resolves) is taken as that area in these comparisons, so that
    a ragged one-voxel thread cannot "widen" by noise.

    Returns a dict: kind ('through', 'blind', 'continues' or 'undecided' if the profile is too short and ``complete``
    is False), k_end (last shell of the entry), k_throat, a_throat (raw smoothed area) and k_widen."""
    As = smooth3(A)
    n = len(As)
    m, kt = np.inf, 0
    for k in range(n):
        a = As[k]
        if a <= 0 and (k + 1 >= n or As[k + 1] <= 0):                 # the pore space ends here
            if k == 0:
                return {"kind": "blind", "k_end": 0, "k_throat": 0, "a_throat": float(As[0]), "k_widen": None}
            return {"kind": "blind", "k_end": k - 1, "k_throat": kt, "a_throat": float(m), "k_widen": None}
        if a < m and a > 0:
            m, kt = a, k
        ref = max(m, floor_area)
        if k > kt and a >= widening_factor * ref and k + 1 < n and As[k + 1] >= widening_factor * ref:
            inside = np.flatnonzero(As[kt:k] <= end_factor * ref)
            return {"kind": "through", "k_end": int(kt + inside.max()), "k_throat": int(kt), "a_throat": float(m), "k_widen": int(k)}
    return {"kind": "continues" if complete else "undecided", "k_end": n - 1, "k_throat": int(kt), "a_throat": float(m if np.isfinite(m) else 0.0), "k_widen": None}


def follow_opening(pore, seeds, s):
    """Follow the pore space inward from one opening until its entry is decided.  The reach grows in steps, so short
    entries (most of them) cost little."""
    floor_area = np.pi * (0.5 * s["min_diameter"]) ** 2
    full = int(np.ceil(s["max_length"]))
    reach = min(max(24, int(np.sqrt(len(seeds) / np.pi))), full)     # start with one radius of the opening, at least 24 voxels
    box = None
    while True:
        g, lo, A = front_profile(pore, seeds, reach, box)
        e = entry_end(A, s["end_factor"], s["widening_factor"], floor_area, complete=reach >= full)
        if e["kind"] != "undecided":
            break
        # Look further.  Whatever lies within the new reach is at most (new - old) voxels from something already
        # reached, so the next box is the box of what was reached plus that margin: a long narrow channel then
        # needs a long narrow box, not a cube around the opening.
        new = min(2 * reach, full)
        got = np.argwhere(g < reach)
        box = (got.min(0) + lo - (new - reach) - 4, got.max(0) + lo + (new - reach) + 5)
        reach = new
    e.update(g=g, lo=lo, A=A, reach=reach)
    return e


# ----------------------------------------------------------------------------- one bone
def _label_points(pos):
    """Connected patches of a set of voxels (26-neighbourhood), from their coordinates: label 0, 1, ... of each voxel."""
    from scipy import sparse
    from scipy.sparse import csgraph
    from scipy.spatial import cKDTree
    if not len(pos):
        return np.empty(0, np.int64)
    pairs = cKDTree(pos).query_pairs(1.75, output_type="ndarray")      # sqrt(3) = 1.73: faces, edges and corners
    g = sparse.coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(len(pos), len(pos)))
    return csgraph.connected_components(g, directed=False)[1]


def labels_in_box(blocks, lo, hi, windows=False, blind=False):
    """Numbers of the tunnels (or of the windows, or of the blind tunnels) at the voxels of a box of the analysed grid, as a dense array of that box."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    out = np.zeros(tuple(hi - lo), np.int32)
    for b in blocks:
        v = b["vox"]
        ok = (b["window"] == windows) & (b["blind"] == blind) & np.all((v >= lo) & (v < hi), axis=1)
        if ok.any():
            q = v[ok] - lo
            out[q[:, 0], q[:, 1], q[:, 2]] = b["id"][ok]
    return out


def _read_block(path, lo, hi):
    import tifffile
    blk = tifffile.imread(str(path), key=range(int(lo[0]), int(hi[0])))
    blk = blk[None] if blk.ndim == 2 else blk
    return np.ascontiguousarray(blk[:, lo[1]:hi[1], lo[2]:hi[2]])


def analyse_bone(sp, bone, s, first_id=1):
    """All openings of one bone in (and a margin beyond) its joint region.
    Returns (table, entries): one row per opening, and for each followed opening its voxels and profile."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    vs, cfg, name = sp["voxel"], sp["cfg"], bone["name"]
    axis = JointAxis(bone, vs)
    limit = s["region_length"].get(name, s["region_length"].get("default"))
    if limit is None:
        log.info("joint tunnels: no region length for '%s' - bone skipped", name)
        return pd.DataFrame(), {}, None
    wide = (1.0 + s["margin"]) * limit
    reach = int(np.ceil(s["max_length"]))
    off = bone["bbox"][:, 0]
    # box of the compartment labels that holds the region, plus the reach of the search
    sv = np.asarray(bone["surface"]["verts"], float) / vs
    near = np.asarray(bone["surface"]["joint_distance"], float) / vs <= wide
    if not near.any():
        return pd.DataFrame(), {}, None
    shape = bone["bbox"][:, 1] - off
    lo = np.clip(np.floor(sv[near].min(0)).astype(int) - off - reach - 6, 0, shape)
    hi = np.clip(np.ceil(sv[near].max(0)).astype(int) - off + reach + 7, 0, shape)
    if bone.get("comp") is not None:                                 # called by the main analysis, with the labels in memory
        comp = np.ascontiguousarray(bone["comp"][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
    else:
        comp = _read_block(bone["labels"], lo, hi)
    # openings: pore voxels that touch the exterior, grouped into patches (26-connected).  Only these voxels are kept,
    # as coordinates, and they are found slab by slab: besides the labels themselves (one byte per voxel) a
    # full-resolution block needs no array of its own size.
    parts = []
    for a in range(0, comp.shape[0], 48):
        a0, a1 = max(a - 1, 0), min(a + 49, comp.shape[0])
        touch = ndi.binary_dilation(comp[a0:a1] == EXTERIOR, _NB)
        touch &= comp[a0:a1] == CANAL
        q = np.argwhere(touch[a - a0:a - a0 + min(48, comp.shape[0] - a)])
        q[:, 0] += a
        parts.append(q)
    open_pos = np.concatenate(parts) if parts else np.empty((0, 3), np.int64)
    del parts
    open_lab = _label_points(open_pos)
    open_flat = np.ravel_multi_index(open_pos.T, comp.shape)          # sorted, as argwhere runs in C order
    g0 = off + lo                                                     # global voxel of the first voxel of the block
    tree = cKDTree(sv)
    sector_of = np.asarray(bone["surface"]["sector_angle"], float)
    ns = int(cfg.n_sectors)
    names = sector_labels(ns, "anatomical" if axis.quality.startswith("anat") else "relative")
    pts_tree, pts = None, bone["points"]
    if pts is not None and len(pts["coords"]):
        pts_vox = np.rint(pts["coords"].astype(np.float64) / vs).astype(np.int64) - g0   # skeleton voxels in block coordinates
        inside_blk = np.all((pts_vox >= 0) & (pts_vox < np.array(comp.shape)), axis=1)
    rows, entries = [], {}
    claimed = []                                                      # (voxels, depth, tunnel) of every counted entry
    tid = first_id
    order = np.argsort(open_lab, kind="stable")
    cuts = np.flatnonzero(np.diff(open_lab[order])) + 1
    for i, grp in enumerate(np.split(order, cuts), 1):
        seeds = open_pos[grp]
        if len(seeds) < s["min_opening"]:
            continue
        c = seeds.mean(0)
        jd = float(axis.distance(c + g0))
        if jd > wide:
            continue
        # an opening that reaches a face of the block which is not a face of the bone's box is incomplete
        cut = bool(np.any((seeds.min(0) == 0) & (lo > 0)) or np.any((seeds.max(0) == np.array(comp.shape) - 1) & (hi < shape)))
        dv, jv = tree.query(c + g0)
        ang = float(sector_of[jv])
        row = {"tunnel": tid, "bone": name, "window": False, "blind_tunnel": False, "shape": "", "z": (c[0] + g0[0]) * vs, "y": (c[1] + g0[1]) * vs, "x": (c[2] + g0[2]) * vs,
               "joint_distance": jd * vs, "in_joint_region": bool(jd <= limit), "sector": names[int(sector_index(ang, ns))], "sector_angle": ang,
               "opening_voxels": int(len(seeds)), "opening_diameter": 2 * np.sqrt(len(seeds) / np.pi) * vs}
        d_open = 2 * np.sqrt(len(seeds) / np.pi)
        if d_open > s["max_opening_diameter"] or cut:
            row.update(kind="wide opening", selected=False, reason="opening wider than the envelope seals reliably" if not cut else "opening cut by the analysed block")
            rows.append(row); tid += 1
            continue
        e = follow_opening(comp, seeds, s)
        g, glo, A = e["g"], e["lo"], e["A"]
        k_end = int(e["k_end"])
        sel = np.argwhere(g < k_end + 1)                              # voxels of the entry, in the box of the search
        gv = g[tuple(sel.T)]
        vox = sel + glo                                               # block coordinates
        # another opening inside the entry?
        vf = np.ravel_multi_index(vox.T, comp.shape)
        j = np.searchsorted(open_flat, vf)
        hit = (j < len(open_flat)) & (open_flat[np.minimum(j, len(open_flat) - 1)] == vf)
        others = [int(o) + 1 for o in np.unique(open_lab[j[hit]]) if int(o) + 1 != i]
        kind = e["kind"]
        if kind in ("blind", "continues") and others:
            kind = "surface channel"
        As = smooth3(A)
        a_t = float(e["a_throat"])
        L = k_end + 1.0
        V = float(len(vox))
        last = vox[gv >= k_end] if (gv >= k_end).any() else vox
        vec = last.mean(0) - c
        dist = float(np.linalg.norm(vec))
        u = vec / dist if dist > 0 else np.zeros(3)
        # outward normal of the surface at the opening: towards the exterior voxels around it
        r_n = int(max(6, np.ceil(1.5 * d_open)))
        a0, a1 = np.maximum(np.round(c).astype(int) - r_n, 0), np.minimum(np.round(c).astype(int) + r_n + 1, comp.shape)
        ex = np.argwhere(comp[a0[0]:a1[0], a0[1]:a1[1], a0[2]:a1[2]] == EXTERIOR) + a0
        bo = np.argwhere(comp[a0[0]:a1[0], a0[1]:a1[1], a0[2]:a1[2]] == BONE) + a0
        nrm = (ex.mean(0) - bo.mean(0)) if len(ex) and len(bo) else np.zeros(3)
        nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
        row.update(kind=kind, length=L * vs, volume=V * vs ** 3,
                   throat_diameter=2 * np.sqrt(max(a_t, 0) / np.pi) * vs, throat_depth=int(e["k_throat"]) * vs,
                   mean_diameter=2 * np.sqrt(V / L / np.pi) * vs, aspect=L / max(2 * np.sqrt(max(a_t, 1e-9) / np.pi), 1e-9),
                   depth_reached=dist * vs, straightness=min(dist / L, 1.0) if L > 0 else np.nan,
                   angle_to_surface_normal=float(np.degrees(np.arccos(np.clip(-(u @ nrm), -1, 1)))) if dist > 0 and nrm.any() else np.nan,
                   angle_to_bone_axis=float(np.degrees(np.arccos(np.clip(abs(u @ axis.e1), 0, 1)))) if dist > 0 else np.nan,
                   widening=float(As[e["k_widen"]] / max(a_t, 1e-9)) if e["k_widen"] is not None else np.nan,
                   resolved=bool(2 * np.sqrt(max(a_t, 0) / np.pi) >= s["min_diameter"]),
                   other_openings=" ".join(str(o) for o in others), searched=int(e["reach"]) * vs)
        # An entry that ends in bone tapers to nothing at its end, so its narrowest cross-section says nothing about its
        # width: the width of a blind entry is the median cross-section over its length.  Whether it is a channel or a
        # depression of the surface is decided against its opening: a channel is deeper than its opening is wide.  (A
        # wide shallow depression with one thin deep corner has a small median width, but a large opening.)
        d_med = 2 * np.sqrt(max(float(np.median(As[:k_end + 1])), 0.0) / np.pi)
        row["median_diameter"] = d_med * vs
        if kind == "blind":
            row.update(aspect=L / max(d_open, d_med, 1e-9), resolved=bool(d_med >= s["min_diameter"]))
        # the centre-line of the main analysis inside the entry: an independent description
        row.update(centreline_length=0.0 if pts is not None else np.nan, centreline_branches=0 if pts is not None else np.nan,
                   pore_diameter_local_thickness=np.nan, branches="")              # no centre-line in the specimen: analysed in "tunnels" mode
        ent = {"vox": vox + g0, "depth": gv, "A": A, "k_end": k_end, "k_throat": int(e["k_throat"]), "k_widen": e["k_widen"], "opening_label": i,
               "centre": c + g0, "direction": u, "points": np.empty(0, int)}
        if pts is not None and len(pts["coords"]):
            mark = np.zeros(g.shape, bool)
            mark[tuple(sel.T)] = True
            loc = pts_vox - glo
            ok = inside_blk & np.all((loc >= 0) & (loc < np.array(g.shape)), axis=1)
            ii = np.flatnonzero(ok)
            ii = ii[mark[tuple(loc[ii].T)]]
            if len(ii):
                kept = np.asarray(pts["kept"], bool)
                pid = pts["path"][ii]
                row_of = np.cumsum(kept) - 1
                br_ids = np.unique(row_of[pid[kept[pid]]])
                row.update(centreline_length=float(pts["dl"][ii].sum()), centreline_branches=int(len(br_ids)),
                           pore_diameter_local_thickness=float(2 * np.median(pts["radius"][ii])), branches=" ".join(str(int(b)) for b in br_ids))
                ent["points"] = ii
        row["shape"] = (("tunnel" if row["aspect"] >= s["min_aspect"] else "window") if kind == "through" else
                        ("blind tunnel" if row["aspect"] >= s["min_aspect"] else "pit") if kind == "blind" else "")
        counted = bool(kind == "through" and row["resolved"] and row["in_joint_region"])
        row["selected"] = bool(counted and row["shape"] == "tunnel")          # a joint tunnel
        row["window"] = bool(counted and row["shape"] == "window")            # a joint window
        # a channel that enters the bone at the joint and ends in bone: counted on its own, never together with the tunnels
        row["blind_tunnel"] = bool(s["include_blind"] and kind == "blind" and row["shape"] == "blind tunnel" and row["resolved"] and row["in_joint_region"])
        row["reason"] = ("" if row["selected"] else
                         "a window: shorter than it is wide" if row["window"] else
                         "a blind tunnel: ends in bone (counted separately)" if row["blind_tunnel"] else
                         "ends in bone, outside the joint region" if kind == "blind" and row["shape"] == "blind tunnel" and row["resolved"] and not row["in_joint_region"] else
                         "a pit: ends in bone and is shallower than its opening is wide" if kind == "blind" and row["shape"] == "pit" and row["resolved"] else
                         "ends in bone, narrower than the scan resolves" if kind == "blind" and not row["resolved"] else
                         "outside the joint region" if kind == "through" and row["resolved"] and not row["in_joint_region"] else
                         "narrower than the scan resolves" if kind == "through" and not row["resolved"] else
                         {"blind": "ends in bone", "continues": "does not widen within the search length",
                          "surface channel": "leads to another opening without widening"}.get(kind, kind))
        rows.append(row)
        entries[tid] = ent
        # label volume: where two entries overlap, the voxel goes to the one that reaches it first
        if row["selected"] or row["window"] or row["blind_tunnel"]:
            claimed.append((vf, gv.astype(np.float32), np.full(len(vf), tid, np.int32)))
        tid += 1
    t = pd.DataFrame(rows)
    # map openings of the label image to tunnel numbers in `other_openings`
    if len(t) and entries:
        to_tid = {e["opening_label"]: k for k, e in entries.items()}
        t["other_openings"] = [" ".join(str(to_tid.get(int(o), 0)) for o in str(v).split()) if isinstance(v, str) and v else "" for v in t.get("other_openings", "")]
    is_window = np.zeros(max(tid, 1) + 1, bool)
    if len(t) and "window" in t:
        is_window[t.loc[t.window.fillna(False).astype(bool), "tunnel"].to_numpy(int)] = True
    if claimed:
        vf = np.concatenate([c[0] for c in claimed]); dp = np.concatenate([c[1] for c in claimed]); ids = np.concatenate([c[2] for c in claimed])
        o = np.lexsort((dp, vf))                                      # per voxel, the entry that reaches it first
        vf, ids = vf[o], ids[o]
        first = np.r_[True, vf[1:] != vf[:-1]]
        vox_l = (np.array(np.unravel_index(vf[first], comp.shape)).T + g0).astype(np.int32)
        ids = ids[first]
    else:
        vox_l, ids = np.empty((0, 3), np.int32), np.empty(0, np.int32)
    is_blind = np.zeros(max(tid, 1) + 1, bool)
    if len(t) and "blind_tunnel" in t:
        is_blind[t.loc[t.blind_tunnel.fillna(False).astype(bool), "tunnel"].to_numpy(int)] = True
    block = {"vox": vox_l, "id": ids, "window": is_window[ids], "blind": is_blind[ids], "origin": g0, "limit": limit, "axis": axis, "sector_names": names}
    return t, entries, block


# ----------------------------------------------------------------------------- one specimen
def _n(n, word):
    """'1 window', '3 windows'."""
    n = int(n)
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def area_scale(unit):
    """(factor, label): areas in result units squared times factor give the unit used for densities."""
    u = str(unit).lower()
    if u in ("um", "µm", "micron", "microns"):
        return 1e-6, "mm²"
    if u == "mm":
        return 1.0, "mm²"
    return 1.0, f"{unit}²"


SUMMARY_COLUMNS = {
    "n_tunnels": ("Joint tunnels", "channels in the joint region that run through the bone wall into a wider pore space, at least as long as wide, and wide enough to be resolved"),
    "n_windows": ("Joint windows", "holes in the bone wall of the joint region that are shorter than they are wide"),
    "n_blind_tunnels": ("Blind joint tunnels", "channels that enter a bone through its surface in the joint region and end in bone, at least as deep as their opening is wide"),
    "blind_tunnels_per_area": ("Blind joint tunnels per surface area", "number of blind joint tunnels per area of the outer bone surface in the joint region"),
    "n_tunnels_all": ("Joint tunnels, through and blind", "joint tunnels that open into a wider pore space plus those that end in bone"),
    "tunnels_all_per_area": ("Joint tunnels, through and blind, per surface area", "both kinds per area of the outer bone surface in the joint region"),
    "blind_diameter_mean": ("Width of the blind tunnels", "mean over the blind tunnels of the median diameter along the entry"),
    "blind_length_mean": ("Length of the blind tunnels", "mean distance from the opening to the end in bone, through the pore space"),
    "blind_volume_total": ("Total volume of the blind tunnels", "sum of the volumes of the blind tunnels"),
    "n_perforations": ("Perforations of the joint surface (tunnels and windows)", "all resolved openings of the joint region that lead into a wider pore space"),
    "windows_per_area": ("Joint windows per surface area", "number of joint windows per area of the outer bone surface in the joint region"),
    "perforations_per_area": ("Perforations per surface area", "joint tunnels and joint windows per area of the outer bone surface in the joint region"),
    "perforated_fraction": ("Share of the joint surface that is perforated (per mille)", "sum of the narrowest cross-sections of tunnels and windows per area of the joint surface"),
    "window_diameter_mean": ("Window diameter", "mean over the windows of the equivalent diameter of the narrowest cross-section"),
    "tunnels_per_area": ("Joint tunnels per surface area", "number of joint tunnels per area of the outer bone surface in the joint region"),
    "opening_fraction": ("Share of the joint surface taken by tunnels (per mille)", "sum of the narrowest cross-sections of the tunnels per area of the joint surface"),
    "throat_diameter_mean": ("Tunnel diameter at the narrowest point", "mean over the tunnels of the equivalent diameter of the narrowest cross-section"),
    "mean_diameter_mean": ("Mean tunnel diameter", "mean over the tunnels of the equivalent diameter averaged along the entry"),
    "length_mean": ("Tunnel length", "mean over the tunnels of the length of the entry, from the surface to where it widens"),
    "volume_total": ("Total volume of the tunnel entries", "sum of the volumes of all entries"),
    "volume_mean": ("Volume of a tunnel entry", "mean volume of one entry"),
    "region_area": ("Area of the joint surface", "outer surface of the bone within the joint region"),
}


def summarise(table, sp, s, areas):
    """One row per bone and one for all analysed bones together."""
    vs = sp["voxel"]
    fa, _ = area_scale(sp["unit"])
    rows = []
    bones = [b["name"] for b in sp["bones"] if b["name"] in areas]
    for name in bones + ["all"]:
        t = table if name == "all" else table[table.bone == name]
        area = (sum(areas.values()) if name == "all" else areas[name]) * fa
        sel = t[t.selected] if len(t) else t
        win = t[t.window.fillna(False).astype(bool)] if len(t) else t
        inreg = t[t.in_joint_region] if len(t) else t
        holes = (np.pi * (sel.throat_diameter / 2) ** 2).sum() if len(sel) else 0.0
        holes_w = (np.pi * (win.throat_diameter / 2) ** 2).sum() if len(win) else 0.0
        r = {"bone": name, "n_tunnels": int(len(sel)), "n_windows": int(len(win)), "n_perforations": int(len(sel) + len(win)), "region_area": area,
             "tunnels_per_area": len(sel) / area if area > 0 else np.nan, "windows_per_area": len(win) / area if area > 0 else np.nan,
             "perforations_per_area": (len(sel) + len(win)) / area if area > 0 else np.nan,
             "opening_fraction": 1000.0 * holes * fa / area if area > 0 else np.nan,
             "perforated_fraction": 1000.0 * (holes + holes_w) * fa / area if area > 0 else np.nan,
             "window_diameter_mean": float(win.throat_diameter.mean()) if len(win) else np.nan}
        for col in ("throat_diameter", "mean_diameter", "length", "aspect", "angle_to_surface_normal"):
            r[col + "_mean"] = float(sel[col].mean()) if len(sel) else np.nan
            r[col + "_median"] = float(sel[col].median()) if len(sel) else np.nan
        r["volume_total"] = float(sel.volume.sum()) if len(sel) else 0.0
        bt = t[t.blind_tunnel.fillna(False).astype(bool)] if len(t) and "blind_tunnel" in t else t.iloc[:0]
        r.update(n_blind_tunnels=int(len(bt)), blind_tunnels_per_area=len(bt) / area if area > 0 else np.nan, n_tunnels_all=int(len(sel) + len(bt)),
                 tunnels_all_per_area=(len(sel) + len(bt)) / area if area > 0 else np.nan,
                 blind_diameter_mean=float(bt.median_diameter.mean()) if len(bt) else np.nan, blind_diameter_median=float(bt.median_diameter.median()) if len(bt) else np.nan,
                 blind_length_mean=float(bt.length.mean()) if len(bt) else np.nan, blind_length_median=float(bt.length.median()) if len(bt) else np.nan,
                 blind_volume_total=float(bt.volume.sum()) if len(bt) else 0.0)
        r["volume_mean"] = float(sel.volume.mean()) if len(sel) else np.nan
        r["n_openings_in_region"] = int(len(inreg))
        for kind in KINDS:
            r["n_" + kind.replace(" ", "_")] = int((inreg.kind == kind).sum()) if len(inreg) else 0
        r["n_through_below_resolution"] = int(((inreg.kind == "through") & ~inreg.resolved.fillna(False).astype(bool)).sum()) if len(inreg) and "resolved" in inreg else 0
        # how much the count depends on where the joint region is made to end
        if len(t) and "resolved" in t:
            ok = t[(t.kind == "through") & t.resolved.fillna(False).astype(bool)]
            lim = {b: s["region_length"].get(b, s["region_length"].get("default", np.nan)) * vs for b in t.bone.unique()}
            rel = ok.joint_distance / ok.bone.map(lim)
            tun = ok["shape"] == "tunnel"
            r["n_tunnels_region_minus_20pct"] = int(((rel <= 0.8) & tun).sum())
            r["n_tunnels_region_plus_20pct"] = int(((rel <= 1.0 + min(s["margin"], 0.2)) & tun).sum())
            # ... and on the length-to-width ratio that separates tunnels from windows
            r["n_tunnels_aspect_minus_25pct"] = int(((rel <= 1.0) & (ok.aspect >= 0.75 * s["min_aspect"])).sum())
            r["n_tunnels_aspect_plus_25pct"] = int(((rel <= 1.0) & (ok.aspect >= 1.25 * s["min_aspect"])).sum())
            okb = t[(t.kind == "blind") & t.resolved.fillna(False).astype(bool)] if s["include_blind"] else t.iloc[:0]
            relb = okb.joint_distance / okb.bone.map(lim)
            r["n_pits"] = int(((relb <= 1.0) & (okb.aspect < s["min_aspect"])).sum())
            r["n_blind_tunnels_region_minus_20pct"] = int(((relb <= 0.8) & (okb.aspect >= s["min_aspect"])).sum())
            r["n_blind_tunnels_region_plus_20pct"] = int(((relb <= 1.0 + min(s["margin"], 0.2)) & (okb.aspect >= s["min_aspect"])).sum())
            r["n_blind_tunnels_aspect_minus_25pct"] = int(((relb <= 1.0) & (okb.aspect >= 0.75 * s["min_aspect"])).sum())
            r["n_blind_tunnels_aspect_plus_25pct"] = int(((relb <= 1.0) & (okb.aspect >= 1.25 * s["min_aspect"])).sum())
        else:
            r["n_tunnels_region_minus_20pct"] = r["n_tunnels_region_plus_20pct"] = r["n_tunnels_aspect_minus_25pct"] = r["n_tunnels_aspect_plus_25pct"] = 0
            r["n_pits"] = r["n_blind_tunnels_region_minus_20pct"] = r["n_blind_tunnels_region_plus_20pct"] = 0
            r["n_blind_tunnels_aspect_minus_25pct"] = r["n_blind_tunnels_aspect_plus_25pct"] = 0
        rows.append(r)
    return pd.DataFrame(rows)


def write_labels(path, shape, blocks, windows=False, blind=False):
    """Label volume of the joint tunnels (or windows) on the grid of the analysed scan: 0 = nothing, n = entry n of the
    table.  Written slice by slice, so a full-resolution scan does not have to fit in memory."""
    import tifffile
    vs_ = [b["vox"][(b["window"] == windows) & (b["blind"] == blind)] for b in blocks]
    is_ = [b["id"][(b["window"] == windows) & (b["blind"] == blind)] for b in blocks]
    V = np.concatenate(vs_) if vs_ else np.empty((0, 3), np.int32)
    I = np.concatenate(is_) if is_ else np.empty(0, np.int32)
    dtype = np.uint8 if (int(I.max()) if len(I) else 0) < 256 else np.uint16
    o = np.argsort(V[:, 0], kind="stable")
    V, I = V[o], I[o]
    start = np.searchsorted(V[:, 0], np.arange(shape[0] + 1))

    def pages():
        for z in range(shape[0]):
            page = np.zeros(shape[1:], dtype)
            a, e = start[z], start[z + 1]
            if e > a:
                page[V[a:e, 1], V[a:e, 2]] = I[a:e]
            yield page
    tifffile.imwrite(str(path), pages(), shape=tuple(shape), dtype=dtype, compression="zlib", photometric="minisblack")


def centreline_table(sp, table, entries_by_bone):
    """The centre-line of the main analysis inside the joint tunnels: one row per point."""
    rows = []
    sel = set(table.loc[table.selected, "tunnel"]) if len(table) else set()
    for b in sp["bones"]:
        pts = b["points"]
        if pts is None:
            continue
        kept = np.asarray(pts["kept"], bool)
        row_of = np.cumsum(kept) - 1
        for tid, e in entries_by_bone.get(b["name"], {}).items():
            ii = e["points"]
            if tid not in sel or not len(ii):
                continue
            pid = pts["path"][ii]
            c = pts["coords"][ii]
            rows.append(pd.DataFrame({"tunnel": tid, "bone": b["name"], "path": pid, "branch": np.where(kept[pid], row_of[pid], -1),
                                      "z": c[:, 0], "y": c[:, 1], "x": c[:, 2], "radius": pts["radius"][ii], "segment_length": pts["dl"][ii]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["tunnel", "bone", "path", "branch", "z", "y", "x", "radius", "segment_length"])


def analyse_specimen(folder, out=None, marked=None, figures=True, **over):
    """Find and measure the joint tunnels of one analysed specimen.

    ``folder``: result folder of the specimen.  ``out``: where to write (default ``<folder>/joint_tunnels``).
    ``marked``: optional label volume of tunnels marked by hand, compared with what is found.
    ``over``: settings that replace those of the specimen's configuration (region_length, max_length, end_factor,
    widening_factor, min_diameter).  Returns a dict with the tables."""
    t0 = time.time()
    sp = load_specimen(folder)
    s = settings_from(sp["cfg"], **over)
    out = Path(out) if out else Path(folder) / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    vs, unit = sp["voxel"], sp["unit"]
    tables, entries_by_bone, blocks, areas = [], {}, {}, {}
    tid = 1
    for b in sp["bones"]:
        t, ent, blk = analyse_bone(sp, b, s, first_id=tid)
        if blk is None:
            continue
        areas[b["name"]] = region_area(b["surface"], blk["limit"], vs)
        blocks[b["name"]] = blk
        entries_by_bone[b["name"]] = ent
        if len(t):
            tables.append(t)
            tid = int(t.tunnel.max()) + 1
        log.info("joint tunnels %s / %s: %d openings up to %.0f %s from the joint end; joint tunnels: %d, windows: %d, blind tunnels: %d", sp["specimen"], b["name"], len(t),
                 (1 + s["margin"]) * blk["limit"] * vs, unit, int(t.selected.sum()) if len(t) else 0, int(t.window.sum()) if len(t) else 0,
                 int(t.blind_tunnel.sum()) if len(t) else 0)
    if not blocks:
        raise ValueError(f"{sp['specimen']}: none of the analysed bones ({', '.join(b['name'] for b in sp['bones'])}) has a region length in "
                         f"tunnel_region_length ({', '.join(s['region_length'])})")
    cols = ["tunnel", "bone", "selected", "window", "blind_tunnel", "kind", "shape", "reason", "in_joint_region", "joint_distance", "sector", "sector_angle", "z", "y", "x",
            "opening_diameter", "throat_diameter", "mean_diameter", "median_diameter", "length", "volume", "aspect", "throat_depth", "depth_reached", "straightness",
            "angle_to_surface_normal", "angle_to_bone_axis", "widening", "resolved", "other_openings", "centreline_length", "centreline_branches",
            "pore_diameter_local_thickness", "branches", "opening_voxels", "searched"]
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=cols)
    table = table.reindex(columns=[c for c in cols if c in table.columns] + [c for c in table.columns if c not in cols])
    table.insert(0, "specimen", sp["specimen"])
    summary = summarise(table, sp, s, areas)
    summary.insert(0, "specimen", sp["specimen"])
    # were the sides of the bone recognised?  Only then is "anterior" the same place in every specimen.
    summary["frame_quality"] = summary.bone.map({k: str(v["axis"].quality) for k, v in blocks.items()}).fillna("")
    centre = centreline_table(sp, table, entries_by_bone)
    table.to_csv(out / "tunnels.csv", index=False)
    summary.to_csv(out / "tunnel_summary.csv", index=False)
    has_network = any(b["points"] is not None for b in sp["bones"])
    if has_network:
        centre.to_csv(out / "tunnel_centreline.csv", index=False, float_format="%.7g")
    elif (out / "tunnel_centreline.csv").is_file():
        (out / "tunnel_centreline.csv").unlink()
    write_labels(out / "tunnel_labels.tif", sp["shape"], list(blocks.values()))
    write_labels(out / "window_labels.tif", sp["shape"], list(blocks.values()), windows=True)
    if s["include_blind"]:
        write_labels(out / "blind_tunnel_labels.tif", sp["shape"], list(blocks.values()), blind=True)
    elif (out / "blind_tunnel_labels.tif").is_file():
        (out / "blind_tunnel_labels.tif").unlink()               # of an earlier run that counted them
    res = {"specimen": sp, "settings": s, "table": table, "summary": summary, "centreline": centre, "entries": entries_by_bone, "blocks": blocks,
           "areas": areas, "out": out, "marked": None}
    if marked is None:                              # analysed before with marked tunnels (e.g. now as part of a study): keep that comparison
        marked = _marked_before(out)
    if marked:
        marked = Path(marked).resolve()
        res["marked"] = compare_marked(res, marked)
        res["marked"]["table"].to_csv(out / "marked_tunnels.csv", index=False)
    else:                                           # no comparison in this run: none of an earlier run may stay next to the new results
        for f in [out / "marked_tunnels.csv", *sorted((out / "figures").glob("marked_*_sections.png"))]:
            if f.is_file():
                f.unlink()
    figs = {}
    if figures:
        try:
            figs = make_figures(res)
        except Exception as e:                                      # figures must not cost the results
            log.exception("joint tunnels: figures failed: %s", e)
        try:
            scene(res, out / "tunnels_3d.html")
        except Exception as e:
            log.exception("joint tunnels: 3D scene failed: %s", e)
        try:
            write_report(res, figs)
        except Exception as e:
            log.exception("joint tunnels: report failed: %s", e)
    fa, area_unit = area_scale(unit)
    info = {"specimen": sp["specimen"], "bonecanalnet": __version__, "analysis_of_specimen": (sp["meta"].get("versions") or {}).get("bonecanalnet"),
            "network": bool(has_network),                   # False: the specimen was analysed in "tunnels" mode, without centre-line
            "settings": describe_settings(s, vs, unit), "voxel_size": vs, "unit": unit, "area_unit": area_unit,
            "label_volume": {"file": "tunnel_labels.tif", "shape": list(sp["shape"]), "voxel_size": vs,
                             "note": "same grid as the analysed scan" + ("" if int(getattr(sp["cfg"], "downsample", 1) or 1) == 1 else
                                                                         f" (the scan was down-sampled x{sp['cfg'].downsample} for the analysis)")},
            "n_tunnels": int(table.selected.sum()) if len(table) else 0, "n_windows": int(table.window.sum()) if len(table) else 0,
            "n_blind_tunnels": int(table.blind_tunnel.sum()) if len(table) else 0,
            "n_openings": int(len(table)), "marked": str(marked) if marked else None,
            "seconds": round(time.time() - t0, 1)}
    (out / "tunnels.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    res["info"] = info
    log.info("joint tunnels %s: tunnels %d, windows %d, blind tunnels %d (%s) -> %s", sp["specimen"], info["n_tunnels"], info["n_windows"], info["n_blind_tunnels"],
             ", ".join(f"{r.bone} {r.n_tunnels} + {r.n_windows} + {r.n_blind_tunnels}" for r in summary.itertuples() if r.bone != "all"), out)
    return res


# ----------------------------------------------------------------------------- tunnels marked by hand
def _marked_before(out):
    """The marked volume an earlier run in this folder was compared with, if that file still exists."""
    try:
        old = json.loads((Path(out) / "tunnels.json").read_text(encoding="utf-8")).get("marked")
    except (OSError, ValueError):
        return None
    if not old:
        return None
    if Path(old).is_file():
        log.info("joint tunnels: compared again with the tunnels marked by hand of the earlier run (%s)", old)
        return old
    log.warning("joint tunnels: the tunnels marked by hand of the earlier run (%s) are no longer found; the comparison is left out", old)
    return None


def read_label_volume(path):
    """Non-zero voxels of a label volume (TIFF or .npy) without loading it whole: (coordinates (n, 3), labels, shape)."""
    import tifffile
    path = Path(path)
    vol = None
    if path.suffix.lower() == ".npy":
        vol = np.load(path, mmap_mode="r")
    else:
        try:
            vol = tifffile.memmap(str(path), mode="r")
            with tifffile.TiffFile(str(path)) as t:
                if tuple(vol.shape) != tuple(t.series[0].shape):
                    vol = None
        except Exception:
            vol = None
    zs, ys, xs, vals = [], [], [], []
    if vol is not None:
        if vol.ndim != 3:
            raise ValueError(f"{path.name}: a 3D volume is needed, this file has the shape {vol.shape}")
        step = max(1, int(2e8 // max(vol.shape[1] * vol.shape[2], 1)))
        for a in range(0, vol.shape[0], step):
            blk = np.asarray(vol[a:a + step])
            z, y, x = np.nonzero(blk)
            if len(z):
                zs.append(z + a); ys.append(y); xs.append(x); vals.append(blk[z, y, x])
        shape = tuple(int(v) for v in vol.shape)
    else:
        with tifffile.TiffFile(str(path)) as t:
            shape = tuple(int(v) for v in t.series[0].shape)
            if len(shape) == 2 and len(t.pages) > 1:
                shape = (len(t.pages),) + shape
            if len(shape) != 3 or len(t.pages) != shape[0]:
                raise ValueError(f"{path.name}: a 3D volume stored slice by slice is needed (shape {shape}, {len(t.pages)} pages)")
            for a in range(shape[0]):
                blk = t.pages[a].asarray()
                y, x = np.nonzero(blk)
                if len(y):
                    zs.append(np.full(len(y), a)); ys.append(y); xs.append(x); vals.append(blk[y, x])
    if not zs:
        raise ValueError(f"{path.name}: the volume holds no marked voxel")
    return np.c_[np.concatenate(zs), np.concatenate(ys), np.concatenate(xs)].astype(np.int64), np.concatenate(vals).astype(np.int64), shape


def compare_marked(res, path):
    """Tunnels marked by hand against the entries that were found.

    For every marked label: what the main analysis has at its voxels (pore, bone, outside), which found entry
    overlaps it most, and how well the two agree (share of the marked volume inside the entry, share of the entry
    inside the marked volume, Dice coefficient, distance between the marked volume and the opening)."""
    sp, table = res["specimen"], res["table"]
    vs = sp["voxel"]
    C, V, shape = read_label_volume(path)
    ratio = np.array(shape, float) / np.array(sp["shape"], float)
    k = int(round(float(np.median(ratio))))
    if k < 1 or not all(0 <= a - k * b < k + 1 for a, b in zip(shape, sp["shape"])):
        raise ValueError(f"The marked volume {tuple(shape)} and the analysed scan {tuple(sp['shape'])} are not on the same grid "
                         "(the same shape, or a whole multiple of it if the analysis was down-sampled, is needed).")
    # every followed entry: voxel -> tunnel (selected tunnels first, then the others)
    owner = {}
    first = table.selected | table.window | table.blind_tunnel if len(table) else None
    order = list(table[first].tunnel) + list(table[~first].tunnel) if len(table) else []
    ent = {tid: e for b in res["entries"].values() for tid, e in b.items()}
    sizes = {}
    for tid in order:
        if tid not in ent:
            continue
        v = ent[tid]["vox"]
        sizes[tid] = len(v)
        for q in map(tuple, v):
            owner.setdefault(q, tid)
    rows, marks = [], {}
    for lab in np.unique(V):
        fine = C[V == lab]
        an = np.unique(fine // k, axis=0)
        cls = {"pore network": 0, "bone": 0, "exterior": 0, "other": 0}
        for b in sp["bones"]:
            lo_b, hi_b = b["bbox"][:, 0], b["bbox"][:, 1]
            ins = np.all((an >= lo_b) & (an < hi_b), axis=1)
            if not ins.any():
                continue
            loc = an[ins] - lo_b
            a0, a1 = loc.min(0), loc.max(0) + 1
            blk = _read_block(b["labels"], a0, a1)
            c = blk[tuple((loc - a0).T)]
            if (c != 6).sum() > sum(cls.values()) - cls["other"]:       # the bone that actually holds it
                cls = {"pore network": int((c == CANAL).sum()), "bone": int((c == BONE).sum()), "exterior": int((c == EXTERIOR).sum()),
                       "other": int(len(an) - (c == CANAL).sum() - (c == BONE).sum() - (c == EXTERIOR).sum())}
        hits = pd.Series([owner.get(tuple(q), 0) for q in an]).value_counts()
        hits = hits[hits.index != 0]
        centre = ((fine.mean(0) + 0.5) / k - 0.5) * vs
        r = {"marked": int(lab), "voxels": int(len(fine)), "volume": float(len(fine) * (vs / k) ** 3), "z": centre[0], "y": centre[1], "x": centre[2],
             "share_pore_network": cls["pore network"] / len(an), "share_bone": cls["bone"] / len(an), "share_exterior": cls["exterior"] / len(an),
             "found_tunnel": 0, "found_kind": "", "found_is_joint_tunnel": False, "marked_inside_found": 0.0, "found_inside_marked": 0.0, "dice": 0.0,
             "all_found": "", "nearest_opening": 0, "distance_to_nearest_opening": np.nan}
        if len(table):
            d = np.linalg.norm(table[["z", "y", "x"]].to_numpy(float) - centre, axis=1)
            j = int(np.argmin(d))
            r["nearest_opening"], r["distance_to_nearest_opening"] = int(table.tunnel.iloc[j]), float(d[j])
        if len(hits):
            best = int(hits.index[0])
            n = int(hits.iloc[0])
            row = table[table.tunnel == best].iloc[0]
            r.update(found_tunnel=best, found_kind=(row["shape"] or row.kind) if row.kind in ("through", "blind") else row.kind, found_is_joint_tunnel=bool(row.selected), marked_inside_found=n / len(an),
                     found_inside_marked=n / sizes[best], dice=2 * n / (len(an) + sizes[best]),
                     all_found=" ".join(f"{int(i)}({100 * c / len(an):.0f}%)" for i, c in hits.items()),
                     found_throat_diameter=row.get("throat_diameter", np.nan), found_length=row.get("length", np.nan))
        rows.append(r)
        marks[int(lab)] = {"fine": fine, "analysed": an, "k": k, "centre": centre}
    return {"table": pd.DataFrame(rows), "marks": marks, "factor": k, "file": str(path)}


# ----------------------------------------------------------------------------- figures
_SECTION_COLOURS = ["#ffffff", "#8c8c8c", "#d5e6f8", "#f3e3a1", "#d9d9d9"]      # outside, bone, pore network, other void, other bone
_TUNNEL, _MARKED, _WINDOW, _BLIND = "#f47230", "#c2189b", "#f2a600", "#12998a"


def _section(sp, centre_vox, normal, half, blocks):
    """Classes of the main analysis and the joint-tunnel labels in a square section around a point (global voxel)."""
    c = np.round(centre_vox).astype(int)
    lo = c - half
    hi = c + half + 1
    lo[normal], hi[normal] = c[normal], c[normal] + 1
    shape = np.array(sp["shape"])
    lo, hi = np.maximum(lo, 0), np.minimum(hi, shape)
    cls = np.full(tuple(hi - lo), 255, np.uint8)
    for b in sp["bones"]:
        blo, bhi = b["bbox"][:, 0], b["bbox"][:, 1]
        a, e = np.maximum(lo, blo), np.minimum(hi, bhi)
        if np.any(e <= a):
            continue
        blk = _read_block(b["labels"], a - blo, e - blo)
        tgt = cls[a[0] - lo[0]:e[0] - lo[0], a[1] - lo[1]:e[1] - lo[1], a[2] - lo[2]:e[2] - lo[2]]
        better = (tgt == 255) | ((tgt == 0) | (tgt == 6)) & (blk != 0) & (blk != 6)
        tgt[better] = blk[better]
    own = labels_in_box(list(blocks.values()), lo, hi)
    win = labels_in_box(list(blocks.values()), lo, hi, windows=True)
    bl = labels_in_box(list(blocks.values()), lo, hi, blind=True)
    look = np.zeros(256, np.uint8)
    look[1] = 1; look[3] = 2; look[[2, 4, 5, 7]] = 3; look[6] = 4
    return np.squeeze(look[cls], axis=normal), np.squeeze(own, axis=normal), np.squeeze(win, axis=normal), lo, np.squeeze(bl, axis=normal)


def _draw_section(ax, sp, centre_vox, normal, half, blocks, highlight=None, marked=None, points=True):
    from matplotlib.colors import ListedColormap
    vs = sp["voxel"]
    img, own, win, lo, bl = _section(sp, centre_vox, normal, half, blocks)
    rows, cols = [i for i in range(3) if i != normal]
    ext = [(lo[cols] - 0.5) * vs, (lo[cols] + img.shape[1] - 0.5) * vs, (lo[rows] + img.shape[0] - 0.5) * vs, (lo[rows] - 0.5) * vs]
    ax.imshow(img, cmap=ListedColormap(_SECTION_COLOURS), vmin=0, vmax=4, interpolation="nearest", extent=ext)
    if (win > 0).any():
        ax.imshow(np.ma.masked_where(win == 0, np.ones(win.shape)), cmap=ListedColormap([_WINDOW]), alpha=0.8, interpolation="nearest", extent=ext)
    if (bl > 0).any():
        ax.imshow(np.ma.masked_where(bl == 0, np.ones(bl.shape)), cmap=ListedColormap([_BLIND]), alpha=0.55 if highlight else 0.85, interpolation="nearest", extent=ext)
    if (own > 0).any():
        ax.imshow(np.ma.masked_where(own == 0, np.ones(own.shape)), cmap=ListedColormap([_TUNNEL]), alpha=0.55 if highlight else 0.85, interpolation="nearest", extent=ext)
    xs = np.linspace(ext[0] + vs / 2, ext[1] - vs / 2, img.shape[1])
    ys = np.linspace(ext[3] + vs / 2, ext[2] - vs / 2, img.shape[0])
    for lab_, col_, edge_ in ((own, _TUNNEL, "#7a2c00"), (bl, _BLIND, "#064a42")):
        if highlight and (lab_ == highlight).any():
            ax.imshow(np.ma.masked_where(lab_ != highlight, np.ones(lab_.shape)), cmap=ListedColormap([col_]), alpha=0.95, interpolation="nearest", extent=ext)
            if min(img.shape) > 1:
                ax.contour(xs, ys, (lab_ == highlight).astype(float), levels=[0.5], colors=[edge_], linewidths=1.2)
    if marked is not None:
        m = np.zeros(img.shape, bool)
        q = marked - lo
        ok = (q[:, normal] == 0) & np.all((q[:, [rows, cols]] >= 0) & (q[:, [rows, cols]] < np.array(img.shape)), axis=1)
        m[q[ok, rows], q[ok, cols]] = True
        if m.any() and min(img.shape) > 1:
            ax.contour(xs, ys, m.astype(float), levels=[0.5], colors=[_MARKED], linewidths=2.0)
    if points:
        c = np.round(centre_vox).astype(int)
        for b in sp["bones"]:
            p = b["points"]
            if p is None:
                continue
            v = p["coords"] / vs
            near = (np.abs(v[:, normal] - c[normal]) <= 1.5) & np.all((v >= lo) & (v < lo + np.array([img.shape[0] if i == rows else img.shape[1] if i == cols else 1e9 for i in range(3)])), axis=1)
            ax.plot(v[near, cols] * vs, v[near, rows] * vs, ".", color="#111111", ms=2.5)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.grid(False)
    return rows, cols


def _section_legend(fig, marked=False, **kw):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(fc=_SECTION_COLOURS[1], label="bone"), Patch(fc=_SECTION_COLOURS[2], label="pore network of the analysis"),
         Patch(fc=_SECTION_COLOURS[0], ec="#999999", label="outside the bone"), Patch(fc=_TUNNEL, label="joint tunnel: its entry"), Patch(fc=_WINDOW, label="window"), Patch(fc=_BLIND, label="blind tunnel (ends in bone)"),
         Line2D([], [], color="#111111", marker=".", ls="", label="centre-line of the pore network")]
    if marked:
        h.insert(5, Line2D([], [], color=_MARKED, lw=2, label="outline of the tunnel marked by hand"))
    fig.legend(handles=h, loc="outside lower center", ncol=len(h), frameon=False, fontsize=8.5, **kw)


def make_figures(res):
    """Static figures of one specimen.  Returns {name: path}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import plots as PL
    sp, s, table, out = res["specimen"], res["settings"], res["table"], res["out"] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    vs, unit = sp["voxel"], sp["unit"]
    figs = {}
    bones = [b for b in sp["bones"] if b["name"] in res["blocks"]]
    sel = table[table.selected] if len(table) else table
    dmax = float(np.nanmax(sel.throat_diameter)) if len(sel) else 1.0
    marker = {"blind": "x", "continues": "^", "surface channel": "s", "wide opening": "P", "through": "o"}
    # ---- 1. where the openings are: distance from the joint end x position around the bone
    fig, axs = plt.subplots(1, len(bones), figsize=(6.4 * len(bones), 4.6), squeeze=False)
    sc = None
    for ax, b in zip(axs[0], bones):
        blk = res["blocks"][b["name"]]
        t = table[table.bone == b["name"]] if len(table) else table
        lim = blk["limit"] * vs
        ax.axhspan(lim, lim * (1 + s["margin"]) * 1.02, color="#f1f1f1", zorder=0)
        ax.axhline(lim, color=PL.INK2, lw=1.0, ls="--", zorder=1)
        ax.text(359, lim, " end of the joint region", va="bottom", ha="right", fontsize=8, color=PL.INK2)
        rest = t[~t.selected & ~t.window & ~t.blind_tunnel] if len(t) else t
        bt = t[t.blind_tunnel] if len(t) else t
        if len(bt):
            ax.scatter(bt.sector_angle, bt.joint_distance, s=18 + 130 * bt.median_diameter / max(dmax, float(bt.median_diameter.max())), marker="v", facecolors=_BLIND,
                       edgecolors="#064a42", linewidths=0.7, alpha=0.9, zorder=2.6)
            for r in bt.itertuples():
                ax.annotate(str(r.tunnel), (r.sector_angle, r.joint_distance), xytext=(5, -9), textcoords="offset points", fontsize=6.5, color="#064a42")
        for kind, g in rest.groupby("kind") if len(rest) else []:
            ax.plot(g.sector_angle, g.joint_distance, marker.get(kind, "o"), ms=5, mfc="none", mec="#9c9c9c", mew=1.1, ls="", zorder=2)
        w = t[t.window] if len(t) else t
        if len(w):
            ax.scatter(w.sector_angle, w.joint_distance, s=14 + 110 * w.throat_diameter / max(dmax, float(w.throat_diameter.max())), marker="s", facecolors=_WINDOW,
                       edgecolors="#8a5f00", linewidths=0.7, alpha=0.9, zorder=2.5)
        g = t[t.selected] if len(t) else t
        if len(g):
            sc = ax.scatter(g.sector_angle, g.joint_distance, s=20 + 160 * g.throat_diameter / dmax, c=g.throat_diameter, cmap=PL.SEQ, vmin=0, vmax=dmax,
                            edgecolors="#0e3d7e", linewidths=0.8, zorder=3)
            for r in g.itertuples():
                ax.annotate(str(r.tunnel), (r.sector_angle, r.joint_distance), xytext=(5, 4), textcoords="offset points", fontsize=7, color=PL.INK)
        names = blk["sector_names"]
        ax.set_xticks(np.arange(len(names)) * 360.0 / len(names))
        ax.set_xticklabels([n.replace("antero", "ant.-").replace("postero", "post.-") for n in names], rotation=35, ha="right")
        ax.set_xlim(-25, 365)
        ax.set_ylim(lim * (1 + s["margin"]) * 1.02, 0)
        ax.set_xlabel("position around the bone"); ax.set_ylabel(f"distance from the joint end ({unit})")
        ax.set_title(f"{b['name']}: {_n(len(g), 'joint tunnel')}, {_n(len(w), 'window')}" + (f", {_n(len(bt), 'blind tunnel')}" if s["include_blind"] else ""))
    if sc is not None:
        fig.colorbar(sc, ax=axs[0].tolist(), label=f"diameter at the narrowest point ({unit})", shrink=0.85)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", mfc=PL.SEQ(0.6), mec="#0e3d7e", ms=8, label="joint tunnel (number as in the table; size and colour = diameter)"),
          Line2D([], [], marker="s", ls="", mfc=_WINDOW, mec="#8a5f00", ms=7, label="window: a hole shorter than it is wide (size = diameter)")]
    if s["include_blind"]:
        hs.append(Line2D([], [], marker="v", ls="", mfc=_BLIND, mec="#064a42", ms=7, label="blind tunnel: ends in bone (size = median diameter)"))
    hs += [Line2D([], [], marker=marker[k], ls="", mfc="none", mec="#9c9c9c", ms=6, label=lab) for k, lab in
           (("through", "not counted: too narrow to resolve, or beyond the joint region"), ("blind", "ends in bone: a pit, too narrow, or beyond the region" if s["include_blind"] else "ends in bone"), ("continues", "does not widen"),
            ("surface channel", "leads to another opening"), ("wide opening", "too wide to follow"))]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, fontsize=8)
    figs["map"] = PL._save(fig, out / "tunnel_map.png")
    # ---- 2. sizes
    if len(sel):
        fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8))
        cols = PL.bone_colors([b["name"] for b in bones])
        for ax, col, lab in ((axs[0], "throat_diameter", f"diameter at the narrowest point ({unit})"), (axs[1], "length", f"length of the entry ({unit})")):
            edges = np.histogram_bin_edges(sel[col].dropna(), bins=min(16, max(6, int(np.sqrt(len(sel)) * 2))))
            ax.hist([sel.loc[sel.bone == b["name"], col].dropna() for b in bones], bins=edges, stacked=True, color=[cols[b["name"]] for b in bones],
                    label=[b["name"] for b in bones], edgecolor="white", linewidth=0.6)
            ax.set_xlabel(lab); ax.set_ylabel("number of joint tunnels")
        axs[0].axvline(s["min_diameter"] * vs, color=PL.INK2, ls=":", lw=1); axs[0].text(s["min_diameter"] * vs, axs[0].get_ylim()[1], " resolution limit", fontsize=7.5, va="top", color=PL.INK2)
        axs[0].legend(fontsize=8)
        for b in bones:
            g = sel[sel.bone == b["name"]]
            axs[2].plot(g.throat_diameter, g.length, "o", ms=5, color=cols[b["name"]], alpha=0.8, label=b["name"])
        axs[2].set_xlabel(f"diameter at the narrowest point ({unit})"); axs[2].set_ylabel(f"length of the entry ({unit})")
        figs["sizes"] = PL._save(fig, out / "tunnel_sizes.png")
    # ---- 3. how an entry is delimited: cross-section against depth
    ent = {tid: e for b in res["entries"].values() for tid, e in b.items()}
    show = list(sel.sort_values("throat_diameter", ascending=False).tunnel[:12]) if len(sel) else []
    if show:
        n = len(show)
        nc = min(4, n)
        fig, axs = plt.subplots(int(np.ceil(n / nc)), nc, figsize=(3.6 * nc, 2.7 * int(np.ceil(n / nc))), squeeze=False, sharey=False)
        for ax, tid in zip(axs.ravel(), show):
            e = ent[tid]
            A = smooth3(e["A"])
            kmax = min(len(A), max(int(e["k_widen"] or e["k_end"]) + 12, 20))
            d = 2 * np.sqrt(A[:kmax] / np.pi) * vs
            x = (np.arange(kmax) + 0.5) * vs
            ax.plot(x, d, color=PL.SERIES[0])
            ax.axvspan(0, (e["k_end"] + 1) * vs, color=_TUNNEL, alpha=0.18, lw=0)
            ax.plot(x[e["k_throat"]], d[e["k_throat"]], "v", color=PL.INK, ms=6)
            if e["k_widen"] is not None and e["k_widen"] < kmax:
                ax.plot(x[e["k_widen"]], d[e["k_widen"]], "^", color=PL.SERIES[7], ms=6)
            r = sel[sel.tunnel == tid].iloc[0]
            ax.set_title(f"tunnel {tid} ({r.bone})", fontsize=9)
            ax.set_ylim(0, None)
        for ax in axs.ravel()[n:]:
            ax.axis("off")
        fig.supxlabel(f"depth below the opening, through the pore space ({unit})", fontsize=9)
        fig.supylabel(f"width of the pore space at that depth ({unit})", fontsize=9)
        hs = [plt.Rectangle((0, 0), 1, 1, fc=_TUNNEL, alpha=0.3, label="the entry"), Line2D([], [], marker="v", ls="", color=PL.INK, label="narrowest point"),
              Line2D([], [], marker="^", ls="", color=PL.SERIES[7], label=f"here the cross-section is {s['widening_factor']:g} x the narrowest: opened into a wider space")]
        fig.legend(handles=hs, loc="outside upper center", ncol=3, fontsize=8)
        figs["profiles"] = PL._save(fig, out / "tunnel_profiles.png")
    # ---- 4. gallery: one section through every tunnel (the 24 widest)
    show = list(sel.sort_values(["bone", "joint_distance"]).tunnel) if len(sel) else []
    if len(show) > 24:
        show = list(sel.sort_values("throat_diameter", ascending=False).tunnel[:24])
        show = list(sel[sel.tunnel.isin(show)].sort_values(["bone", "joint_distance"]).tunnel)
    if show:
        n = len(show)
        nc = min(6, n)
        fig, axs = plt.subplots(int(np.ceil(n / nc)), nc, figsize=(2.9 * nc, 3.05 * int(np.ceil(n / nc))), squeeze=False)
        for ax, tid in zip(axs.ravel(), show):
            e = ent[tid]
            r = sel[sel.tunnel == tid].iloc[0]
            normal = int(np.argmin(np.abs(e["direction"]))) if np.any(e["direction"]) else 0
            half = int(max(28, 1.6 * r.length / vs, 2.2 * r.opening_diameter / vs))
            _draw_section(ax, sp, e["vox"].mean(0), normal, half, res["blocks"], highlight=tid)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{tid} · {r.bone} · {r.throat_diameter:.0f} × {r.length:.0f} {unit}", fontsize=8.5)
            span = 2 * half * vs
            bar = max([v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if v <= 0.35 * span], default=0.35 * span)
            x0, y0 = ax.get_xlim()[0] + 0.06 * (2 * half * vs), ax.get_ylim()[0] - 0.06 * (2 * half * vs)
            ax.plot([x0, x0 + bar], [y0, y0], color=PL.INK, lw=2.2, solid_capstyle="butt")
            ax.text(x0, y0 - 0.02 * (2 * half * vs), f"{bar:.0f} {unit}", fontsize=7, va="bottom")
        for ax in axs.ravel()[n:]:
            ax.axis("off")
        _section_legend(fig)
        figs["gallery"] = PL._save(fig, out / "tunnel_sections.png")
    # ---- 4b. the same for the blind tunnels (the 18 with the largest volume)
    bt = table[table.blind_tunnel] if len(table) else table
    stale = out / "blind_tunnel_sections.png"
    if len(bt):
        show = list(bt.sort_values("volume", ascending=False).tunnel[:18])
        show = list(bt[bt.tunnel.isin(show)].sort_values(["bone", "joint_distance"]).tunnel)
        n = len(show)
        nc = min(6, n)
        fig, axs = plt.subplots(int(np.ceil(n / nc)), nc, figsize=(2.9 * nc, 3.05 * int(np.ceil(n / nc))), squeeze=False)
        for ax, tid in zip(axs.ravel(), show):
            e = ent[tid]
            r = bt[bt.tunnel == tid].iloc[0]
            normal = int(np.argmin(np.abs(e["direction"]))) if np.any(e["direction"]) else 0
            half = int(max(28, 1.6 * r.length / vs, 2.2 * r.opening_diameter / vs))
            _draw_section(ax, sp, e["vox"].mean(0), normal, half, res["blocks"], highlight=tid)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{tid} · {r.bone} · {r.median_diameter:.0f} × {r.length:.0f} {unit}", fontsize=8.5)
        for ax in axs.ravel()[n:]:
            ax.axis("off")
        _section_legend(fig)
        figs["blind_gallery"] = PL._save(fig, stale)
    elif stale.is_file():
        stale.unlink()
    # ---- 5. tunnels marked by hand
    if res.get("marked"):
        mk = res["marked"]
        for lab, m in mk["marks"].items():
            row = mk["table"][mk["table"].marked == lab].iloc[0]
            fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.9))
            ext = (m["analysed"].max(0) - m["analysed"].min(0)).max()
            half = int(max(40, 1.4 * ext))
            names = ("axis 0 / z", "axis 1 / y", "axis 2 / x")
            for ax, normal in zip(axs, (0, 1, 2)):
                c = np.round(m["analysed"].mean(0)).astype(int)
                plane = m["analysed"][m["analysed"][:, normal] == c[normal]]
                rows, cols = _draw_section(ax, sp, c, normal, half, res["blocks"], highlight=int(row.found_tunnel) or None, marked=plane)
                ax.set_xlabel(f"{names[cols]} ({unit})"); ax.set_ylabel(f"{names[rows]} ({unit})")
                ax.set_title(f"section at {names[normal]} = {c[normal] * vs:.0f} {unit}", fontsize=9)
            _section_legend(fig, marked=True)
            txt = (f"found as tunnel {int(row.found_tunnel)} ({row.found_kind}): {100 * row.marked_inside_found:.0f} % of the marked volume lies in the entry"
                   if row.found_tunnel else "no entry found here")
            fig.suptitle(f"{sp['specimen']} · tunnel {lab} marked by hand · {txt} · {100 * row.share_pore_network:.0f} % of the marked volume is pore space, "
                         f"{100 * row.share_bone:.0f} % bone", fontsize=10, x=0.01, ha="left")
            figs[f"marked_{lab}"] = PL._save(fig, out / f"marked_{lab}_sections.png")
    return figs


# ----------------------------------------------------------------------------- 3D scene
def scene(res, path, max_points=600_000):
    """Interactive scene: the bones, the whole pore network, and the joint tunnels (their entries as solids coloured
    by diameter, their openings as markers with the numbers of the table)."""
    import plotly.graph_objects as go
    from scipy import ndimage as ndi
    from skimage.measure import marching_cubes
    from . import viz3d as V3
    sp, s, table = res["specimen"], res["settings"], res["table"]
    vs, unit = sp["voxel"], sp["unit"]
    f32 = np.float32
    fig = go.Figure()
    sel = table[table.selected] if len(table) else table
    dmax = float(np.nanmax(sel.throat_diameter)) if len(sel) else 1.0
    scale = [[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]]
    n_all = sum(len(b["points"]["coords"]) for b in sp["bones"] if b["points"] is not None) or 1
    views = {}
    for b in sp["bones"]:
        name = b["name"]
        if b["surface"] is not None:
            v, f = np.asarray(b["surface"]["verts"], float), np.asarray(b["surface"]["faces"])
            fig.add_trace(go.Mesh3d(x=v[:, 0].astype(f32), y=v[:, 2].astype(f32), z=v[:, 1].astype(f32), i=f[:, 0].astype(np.int32), j=f[:, 1].astype(np.int32),
                                    k=f[:, 2].astype(np.int32), color="#9c9c9c", opacity=0.10, name=f"{name}: bone surface", hoverinfo="skip", showlegend=True))
        p = b["points"]
        if p is not None and len(p["coords"]):
            idx, _, _ = V3._polylines(p, max(int(max_points * len(p["coords"]) / n_all), 50_000))
            c = p["coords"]
            cat = lambda col: np.concatenate([np.r_[c[ii, col], np.nan] for ii in idx]).astype(f32)
            fig.add_trace(go.Scatter3d(x=cat(0), y=cat(2), z=cat(1), mode="lines", line=dict(width=2, color="#b7cdea"), connectgaps=False,
                                       name=f"{name}: whole pore network (centre-line)", hoverinfo="skip"))
        blk = res["blocks"].get(name)
        if blk is None:
            continue
        lim = blk["limit"] * vs
        jd = np.asarray(b["surface"]["joint_distance"], float)
        sv = np.asarray(b["surface"]["verts"], float)
        ring = np.abs(jd - lim) <= max(1.5 * vs, 0.01 * lim)
        if ring.any():
            fig.add_trace(go.Scatter3d(x=sv[ring, 0], y=sv[ring, 2], z=sv[ring, 1], mode="markers", marker=dict(size=1.8, color="#555555"),
                                       name=f"{name}: end of the joint region ({lim:.0f} {unit} from the joint end)", hoverinfo="name"))
        inreg = sv[jd <= lim]
        if len(inreg):
            views[name] = (inreg.min(0) - 0.05 * lim, inreg.max(0) + 0.05 * lim)
        t = sel[sel.bone == name] if len(sel) else sel
        tw = table[(table.bone == name) & table.window] if len(table) else table
        tb = table[(table.bone == name) & table.blind_tunnel] if len(table) else table
        for kind, tab in (("tunnel", t), ("window", tw), ("blind tunnel", tb)):
            V, F, D, TX = [], [], [], []
            n_v = 0
            for r in tab.itertuples():
                vox = blk["vox"][blk["id"] == r.tunnel]
                if not len(vox):
                    continue
                a0 = vox.min(0) - 2
                m = np.zeros(tuple(vox.max(0) - a0 + 3), np.float32)
                m[tuple((vox - a0).T)] = 1
                try:
                    v, f, _, _ = marching_cubes(ndi.gaussian_filter(m, 0.6), 0.5)
                except (ValueError, RuntimeError):
                    continue
                V.append((v + a0) * vs); F.append(f + n_v); D.append(np.full(len(v), r.throat_diameter)); TX += [f"{kind} {r.tunnel}"] * len(v)
                n_v += len(v)
            if not V:
                continue
            g, f = np.vstack(V), np.vstack(F)
            common = dict(x=g[:, 0].astype(f32), y=g[:, 2].astype(f32), z=g[:, 1].astype(f32), i=f[:, 0].astype(np.int32), j=f[:, 1].astype(np.int32),
                          k=f[:, 2].astype(np.int32), opacity=1.0, showlegend=True, flatshading=False, text=TX, hovertemplate="%{text}<extra></extra>")
            if kind == "tunnel":
                fig.add_trace(go.Mesh3d(intensity=np.concatenate(D).astype(f32), colorscale=scale, cmin=0, cmax=dmax, showscale=name == sel.bone.iloc[0],
                                        colorbar=dict(title=f"diameter at the<br>narrowest point ({unit})", len=0.45, x=1.0),
                                        name=f"{name}: joint tunnels (entries)", **common))
            elif kind == "window":
                fig.add_trace(go.Mesh3d(color=_WINDOW, name=f"{name}: windows (holes shorter than wide)", **common))
            else:
                fig.add_trace(go.Mesh3d(color=_BLIND, name=f"{name}: blind tunnels (end in bone)", **common))
        if len(tb):
            txt = [f"blind tunnel {r.tunnel} · {name}<br>median width {r.median_diameter:.0f} {unit}, length {r.length:.0f} {unit}"
                   f"<br>{r.joint_distance:.0f} {unit} from the joint end, {r.sector}" for r in tb.itertuples()]
            fig.add_trace(go.Scatter3d(x=tb.z, y=tb.x, z=tb.y, mode="markers+text", text=[str(i) for i in tb.tunnel], textposition="top center",
                                       textfont=dict(size=10, color="#064a42"), marker=dict(size=4, symbol="diamond", color=_BLIND, line=dict(width=1, color="#064a42")),
                                       name=f"{name}: openings of the blind tunnels", hovertext=txt, hoverinfo="text"))
        if len(tw):
            txt = [f"window {r.tunnel} · {name}<br>{r.throat_diameter:.0f} {unit} wide, {r.length:.0f} {unit} long" for r in tw.itertuples()]
            fig.add_trace(go.Scatter3d(x=tw.z, y=tw.x, z=tw.y, mode="markers", marker=dict(size=3.5, symbol="square", color=_WINDOW, line=dict(width=1, color="#8a5f00")),
                                       name=f"{name}: openings of the windows", hovertext=txt, hoverinfo="text"))
        if len(t):
            txt = [f"tunnel {r.tunnel} · {name}<br>narrowest {r.throat_diameter:.0f} {unit}, mean {r.mean_diameter:.0f} {unit}<br>length {r.length:.0f} {unit}"
                   f"<br>{r.joint_distance:.0f} {unit} from the joint end, {r.sector}" for r in t.itertuples()]
            fig.add_trace(go.Scatter3d(x=t.z, y=t.x, z=t.y, mode="markers+text", text=[str(i) for i in t.tunnel], textposition="top center",
                                       textfont=dict(size=11, color="#111111"), marker=dict(size=5, symbol="diamond", color="#f47230", line=dict(width=1, color="#7a2c00")),
                                       name=f"{name}: openings of the joint tunnels (numbers of the table)", hovertext=txt, hoverinfo="text"))
        rest = table[(table.bone == name) & ~table.selected & ~table.window & ~table.blind_tunnel] if len(table) else table
        if len(rest):
            txt = [f"opening {r.tunnel} · {name}<br>{r.kind}: {r.reason}" for r in rest.itertuples()]
            fig.add_trace(go.Scatter3d(x=rest.z, y=rest.x, z=rest.y, mode="markers", marker=dict(size=3.5, symbol="circle-open", color="#777777"),
                                       name=f"{name}: other openings (not counted)", hovertext=txt, hoverinfo="text", visible="legendonly"))
    cl = res["centreline"]
    if len(cl):
        fig.add_trace(go.Scatter3d(x=cl.z, y=cl.x, z=cl.y, mode="markers", marker=dict(size=2.2, color="#111111"),
                                   name="centre-line of the pore network inside the tunnels", hoverinfo="name"))
    flags = []
    if res.get("marked"):
        mk = res["marked"]
        k = mk["factor"]
        for n, (lab, m) in enumerate(mk["marks"].items()):
            fine = m["fine"]
            lo = fine.min(0)
            mask = np.zeros(tuple(fine.max(0) - lo + 1), np.float32)
            mask[tuple((fine - lo).T)] = 1
            try:
                v, f, _, _ = marching_cubes(ndi.gaussian_filter(np.pad(mask, 2), 0.7), 0.5)
                g = ((v - 2 + lo + 0.5) / k - 0.5) * vs
                fig.add_trace(go.Mesh3d(x=g[:, 0].astype(f32), y=g[:, 2].astype(f32), z=g[:, 1].astype(f32), i=f[:, 0].astype(np.int32), j=f[:, 1].astype(np.int32),
                                        k=f[:, 2].astype(np.int32), color=_MARKED, opacity=0.30, name=f"marked by hand: {lab}", showlegend=True, hoverinfo="name"))
            except (ValueError, RuntimeError):
                pass
            row = mk["table"][mk["table"].marked == lab].iloc[0]
            c = m["centre"]
            flags.append(dict(x=float(c[0]), y=float(c[2]), z=float(c[1]), text=f"<b>marked {lab}</b><br>" + (f"found: tunnel {int(row.found_tunnel)}" if row.found_tunnel else "not found"),
                              ax=[70, -90, 70, -90][n % 4], ay=[-55, -55, 45, 45][n % 4], showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor=_MARKED,
                              font=dict(size=12, color="#111111"), bgcolor="rgba(255,255,255,0.9)", bordercolor=_MARKED, borderwidth=2, borderpad=3))

    view = zoom_view
    buttons = [dict(label="View: whole specimen", method="relayout", args=[WHOLE_VIEW])]
    if views:
        lo = np.min([v[0] for v in views.values()], axis=0)
        hi = np.max([v[1] for v in views.values()], axis=0)
        buttons.append(dict(label="The joint", method="relayout", args=[view(lo, hi)]))
        for name, (a, e) in views.items():
            buttons.append(dict(label=f"Joint region of the {name}", method="relayout", args=[view(a, e)]))
    summ = res["summary"]
    _, au = area_scale(unit)
    line = " · ".join(f"{r.bone}: {_n(r.n_tunnels, 'joint tunnel')} ({r.tunnels_per_area:.1f} per {au}), {_n(r.n_windows, 'window')}" + (f", {_n(r.n_blind_tunnels, 'blind tunnel')}" if res["settings"]["include_blind"] else "") for r in summ.itertuples() if r.bone != "all")
    fig.update_layout(
        template="plotly_white", margin=dict(l=0, r=0, t=95, b=0), height=900,
        title=dict(text=f"Joint tunnels — {sp['specimen']}<br><sup>{line}<br>Blue solids: the entries of the tunnels, coloured by their narrowest diameter; yellow: windows (holes shorter than wide); green: blind tunnels (end in bone). "
                        "Diamonds: the openings of the tunnels, numbered as in tunnels.csv. Dotted ring: end of the joint region.</sup>",
                   font=dict(size=14), y=0.985, yanchor="top"),
        scene=dict(aspectmode="data", camera=dict(eye=dict(x=0.3, y=-2.0, z=1.0)), annotations=flags,
                   xaxis=dict(title=f"axis 0 / z ({unit})"), yaxis=dict(title=f"axis 2 / x ({unit})"), zaxis=dict(title=f"axis 1 / y ({unit})")),
        legend=dict(x=0.0, y=0.92, bgcolor="rgba(255,255,255,0.75)", font=dict(size=11)),
        updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.0, xanchor="left", yanchor="bottom", buttons=buttons, showactive=True, active=0)])
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    return str(path)


WHOLE_VIEW = {"scene.xaxis.autorange": True, "scene.yaxis.autorange": True, "scene.zaxis.autorange": True, "scene.aspectmode": "data",
              "scene.camera": {"eye": {"x": 0.3, "y": -2.0, "z": 1.0}, "center": {"x": 0, "y": 0, "z": 0}, "up": {"x": 0, "y": 0, "z": 1}}}


def zoom_view(a, e):
    """Plotly relayout arguments that zoom a 3D scene to the box from ``a`` to ``e`` (z, y, x in scene units).

    The box of the scene gets the proportions of the zoomed ranges.  With the proportions of the whole data
    (aspectmode 'data'), which is right for the whole specimen, a part of it would be drawn stretched."""
    a, e = np.asarray(a, float), np.asarray(e, float)
    pad = 0.04 * float((e - a).max())
    a, e = a - pad, e + pad
    ext = np.maximum(e - a, 1e-6)
    r = 1.3 * ext / ext.max()
    return {"scene.xaxis.range": [float(a[0]), float(e[0])], "scene.yaxis.range": [float(a[2]), float(e[2])], "scene.zaxis.range": [float(a[1]), float(e[1])],
            "scene.xaxis.autorange": False, "scene.yaxis.autorange": False, "scene.zaxis.autorange": False,
            "scene.aspectmode": "manual", "scene.aspectratio": {"x": float(r[0]), "y": float(r[2]), "z": float(r[1])},
            "scene.camera": {"eye": {"x": 0.9, "y": -1.9, "z": 1.0}, "center": {"x": 0, "y": 0, "z": 0}, "up": {"x": 0, "y": 0, "z": 1}}}


# ----------------------------------------------------------------------------- report of one specimen
TABLE_LABELS = {
    "tunnel": ("tunnel", "number of the entry; the same number is the value of its voxels in tunnel_labels.tif"),
    "bone": ("bone", "bone that holds it"),
    "kind": ("kind", "through = opens into a wider pore space; blind = ends in bone; continues = stays narrow for the whole search length; "
                     "surface channel = leads to another opening without widening; wide opening = too wide to follow"),
    "reason": ("why not counted", "empty for a joint tunnel"),
    "joint_distance": ("distance from the joint end", "position of the opening along the bone, counted from its joint end"),
    "sector": ("side of the bone", "position of the opening around the bone"),
    "opening_diameter": ("opening", "equivalent diameter of the opening on the bone surface (usually wider than the channel: a funnel)"),
    "throat_diameter": ("narrowest diameter", "equivalent diameter of the narrowest cross-section of the entry"),
    "mean_diameter": ("mean diameter", "equivalent diameter averaged along the entry (from its volume and length)"),
    "median_diameter": ("median diameter", "median over the depth of the entry of the equivalent diameter of its cross-section; the width of a blind tunnel"),
    "length": ("length", "from the surface to where the channel widens, measured through the pore space"),
    "volume": ("volume", "volume of the entry"),
    "aspect": ("length / width", "length divided by the narrowest diameter (for an entry that ends in bone: depth divided by the diameter of its opening); a tunnel is at least as long as wide"),
    "shape": ("tunnel or window", "tunnel = at least as long as it is wide at its narrowest point; window = shorter"),
    "angle_to_surface_normal": ("angle to the surface (deg)", "0 = the entry runs straight into the bone, 90 = along the surface"),
    "angle_to_bone_axis": ("angle to the bone axis (deg)", "0 = along the bone, 90 = across it"),
    "widening": ("widening", "cross-section where the channel has opened, divided by the narrowest one"),
    "centreline_length": ("centre-line inside", "length of the centre-line of the main analysis inside the entry"),
    "pore_diameter_local_thickness": ("pore diameter (main analysis)", "median pore diameter of the main analysis (local thickness) along that centre-line; an independent measure of the width"),
    "branches": ("branches", "rows of branches.csv that run through the entry"),
}


def write_report(res, figs):
    """tunnel_report.html of one specimen."""
    import html as H
    from . import report as R
    sp, s, table, summ, out = res["specimen"], res["settings"], res["table"], res["summary"], res["out"]
    vs, unit = sp["voxel"], sp["unit"]
    _, au = area_scale(unit)
    ds = describe_settings(s, vs, unit)
    sel = table[table.selected] if len(table) else table
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Joint tunnels - {H.escape(sp['specimen'])}</title><style>{R.CSS} li{{margin:5px 0}} "
         ".key{background:#fff;border:1px solid #e3e3e3;border-left:4px solid #257de0;padding:8px 16px;margin:10px 0}</style></head><body><main>",
         f"<h1>Joint tunnels: {H.escape(sp['specimen'])}</h1><div class='sub'>Channels that enter the bone through its surface at the joint · additional analysis "
         f"on the results of the main analysis (BoneCanalNet {H.escape(str((sp['meta'].get('versions') or {}).get('bonecanalnet', '?')))}), which it does not change · "
         f"lengths in {unit}</div>"]
    # ---- findings
    items = []
    ds_blind = bool(res["settings"]["include_blind"])
    has_net = any(b["points"] is not None for b in sp["bones"])
    for r in summ.itertuples():
        if r.bone == "all":
            continue
        if r.n_tunnels:
            items.append(f"<b>{r.bone.capitalize()}:</b> {_n(r.n_tunnels, 'joint tunnel')} on {r.region_area:.2f} {au} of joint surface ({r.tunnels_per_area:.1f} per {au}). "
                         f"Narrowest diameter: median {r.throat_diameter_median:.0f} {unit} (mean {r.throat_diameter_mean:.0f}); length of the entry: median "
                         f"{r.length_median:.0f} {unit} (mean {r.length_mean:.0f}).")
        else:
            items.append(f"<b>{r.bone.capitalize()}:</b> no joint tunnel on {r.region_area:.2f} {au} of joint surface.")
        if r.n_windows:
            items.append(f"{r.bone.capitalize()}: {_n(r.n_windows, 'window')} (a hole through the bone wall that is shorter than it is wide; mean diameter "
                         f"{r.window_diameter_mean:.0f} {unit}). Tunnels and windows together perforate {r.perforated_fraction:.1f} per mille of the joint surface.")
        if ds_blind and r.n_blind_tunnels:
            items.append(f"{r.bone.capitalize()}: {_n(r.n_blind_tunnels, 'blind tunnel')} (a channel that enters the bone and ends in bone, at least as deep as its opening is wide): "
                         f"median width {r.blind_diameter_median:.0f} {unit}, median length {r.blind_length_median:.0f} {unit}. Counted separately from the tunnels above.")
        elif ds_blind:
            items.append(f"{r.bone.capitalize()}: no blind tunnel.")
        other = [(r.n_through_below_resolution, "open into a wider space but are too narrow to be resolved"),
                 (r.n_blind - r.n_blind_tunnels if ds_blind else r.n_blind, "end in bone and are not counted (pits shallower than their opening is wide, or too narrow)" if ds_blind else "end in bone"),
                 (r.n_continues, "stay narrow for the whole search length"), (r.n_surface_channel, "lead to another opening"), (r.n_wide_opening, "are too wide to follow")]
        other = [f"{n} {txt}" for n, txt in other if n]
        if other:
            items.append(f"{r.bone.capitalize()}, other openings in the joint region (listed, not counted): " + "; ".join(other) + ".")
    h.append("<h2>1 · What was found</h2><div class='key'><ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul></div>")
    h.append(f"<p>Files: <a href='tunnels_3d.html'><b>tunnels_3d.html</b></a> (the tunnels in 3D" + (" over the whole pore network" if has_net else "") + "), "
             "<code>tunnels.csv</code> (one row per opening), <code>tunnel_labels.tif</code> (the entries of the tunnels as a label volume on the grid of the analysed scan; "
             "value = tunnel number), <code>window_labels.tif</code> (the same for the windows)" + (", <code>blind_tunnel_labels.tif</code> (the same for the blind tunnels)" if ds_blind else "") + ", " + ("<code>tunnel_centreline.csv</code> (the centre-line of the pore network inside the entries), " if has_net else "") + "<code>tunnel_summary.csv</code>.</p>"
             + ("" if has_net else "<p class='sub'>This specimen was analysed in the mode <code>analysis: tunnels</code>: bone, pore space, joint end and surface were computed as in "
                "the full analysis, the centre-line and the measures of the whole pore network were not. The tunnels themselves are the same in both modes.</p>"))
    # ---- definitions
    rl = ", ".join(f"{k}: {v:.0f} {unit}" for k, v in ds["region_length"].items())
    h.append("<h2>2 · What a joint tunnel is here</h2><ul>"
             f"<li><b>Joint region</b>: the surface of a bone within a set distance of its joint end, measured along the bone ({H.escape(rl)}). "
             "The distance is a setting (<code>tunnel_region_length</code>); the figure below shows where it ends.</li>"
             "<li><b>Opening</b>: a place where the pore space of the bone reaches its outer surface.</li>"
             f"<li><b>Entry</b>: from each opening the pore space is followed inward, and its width is measured at every depth. A channel keeps its width; "
             f"where it opens into a marrow space the width grows quickly. The entry ends where the cross-section exceeds {ds['end_factor']:g} times the narrowest one, "
             f"provided it goes on to reach {ds['widening_factor']:g} times (twice the diameter). What lies behind that point is not part of the entry.</li>"
             f"<li><b>Tunnel or window</b>: an entry that opens into a wider space is a <i>tunnel</i> if it is at least {ds['min_aspect']:g} times as long as it is wide at its narrowest "
             "point: it travels through bone. A shorter one is a <i>window</i>, a hole in a wall that is thinner than the hole is wide. Both are counted, separately.</li>"
             + (f"<li><b>Blind tunnel</b>: an entry that ends in bone instead of opening into a wider space, with no other opening. Its cross-section shrinks to nothing at its end, "
                f"so its width is the median over its length. It is counted, on its own, if it is at least {ds['min_aspect']:g} times as deep as its opening is wide and at least "
                f"{ds['min_diameter']:.0f} {unit} wide; a shallower one is a pit of the surface and is listed only. \"Ends in bone\" means: at the resolution of this scan. "
                "A channel that goes on narrower than three voxels looks the same.</li>" if ds_blind else "") +
             f"<li><b>Joint tunnel</b>: a tunnel in the joint region whose narrowest point is at least {ds['min_diameter']:.0f} {unit} wide "
             "(narrower channels are not resolved reliably by the scan). Entries that end in bone, never widen, or lead back to the surface are listed but not counted.</li></ul>")
    if figs.get("map"):
        h.append("<h2>3 · Where the tunnels are</h2><p class='sub'>Every opening found up to 20 % beyond the joint region. Vertical: distance from the joint end; "
                 "horizontal: position around the bone.</p>" + R._img(figs["map"]))
    cols = ["bone", "n_tunnels", "n_windows"] + (["n_blind_tunnels"] if ds_blind else []) + ["region_area", "tunnels_per_area", "perforated_fraction", "throat_diameter_median", "throat_diameter_mean", "length_median", "length_mean",
            "volume_total", "n_tunnels_region_minus_20pct", "n_tunnels_region_plus_20pct", "n_tunnels_aspect_minus_25pct", "n_tunnels_aspect_plus_25pct"]
    if ds_blind:
        cols += ["blind_diameter_median", "blind_length_median", "n_blind_tunnels_region_minus_20pct", "n_blind_tunnels_region_plus_20pct"]
    labels = {"n_blind_tunnels": "blind tunnels", "blind_diameter_median": "blind: width, median", "blind_length_median": "blind: length, median",
              "n_blind_tunnels_region_minus_20pct": "blind: count with a region 20 % shorter", "n_blind_tunnels_region_plus_20pct": "blind: count with a region 20 % longer",
              "n_tunnels": "joint tunnels", "n_windows": "windows", "region_area": f"joint surface ({au})", "tunnels_per_area": f"tunnels per {au}",
              "perforated_fraction": "perforated share of the surface (per mille)", "n_tunnels_aspect_minus_25pct": "tunnels if 25 % shorter ones counted",
              "n_tunnels_aspect_plus_25pct": "tunnels if only 25 % longer ones counted", "opening_fraction": "share of the surface (per mille)",
              "throat_diameter_median": "narrowest diameter, median", "throat_diameter_mean": "narrowest diameter, mean", "length_median": "length, median", "length_mean": "length, mean",
              "volume_total": f"total volume ({unit}³)", "n_tunnels_region_minus_20pct": "count with a region 20 % shorter", "n_tunnels_region_plus_20pct": "count with a region 20 % longer"}
    h.append("<h3>Per bone</h3>" + R._table(summ[[c for c in cols if c in summ]], labels=labels, source="tunnel_summary.csv")
             + "<p class='cols'>The last four columns show how much the count of tunnels depends on two settings: where the joint region is made to end, and how long an "
               "entry must be, relative to its width, to count as a tunnel and not as a window.</p>")
    n = 4
    if figs.get("sizes"):
        h.append(f"<h2>{n} · How wide and how long</h2>" + R._img(figs["sizes"])); n += 1
    if figs.get("gallery"):
        h.append(f"<h2>{n} · The entries in section</h2><p class='sub'>One section through each joint tunnel, in the plane that best contains its direction"
                 + (" (the 24 widest of them)" if len(sel) > 24 else "") + ". Title: number · bone · narrowest diameter × length.</p>" + R._img(figs["gallery"])); n += 1
    if figs.get("blind_gallery"):
        nb = int(table.blind_tunnel.sum())
        h.append(f"<h2>{n} · The blind tunnels in section</h2><p class='sub'>One section through each blind tunnel (green)"
                 + (" (the 18 largest of them)" if nb > 18 else "") + ". Title: number · bone · median width × length.</p>" + R._img(figs["blind_gallery"])); n += 1
    if figs.get("profiles"):
        h.append(f"<h2>{n} · How an entry is delimited</h2><p class='sub'>Width of the pore space against depth below the opening, for the widest tunnels. "
                 "The shaded stretch is the entry.</p>" + R._img(figs["profiles"])); n += 1
    if res.get("marked"):
        mk = res["marked"]["table"]
        h.append(f"<h2>{n} · Tunnels marked by hand</h2><p class='sub'>Label volume <code>{H.escape(Path(res['marked']['file']).name)}</code> compared with the entries found.</p>")
        lab = {"marked": "marked label", "share_pore_network": "share that is pore space", "share_bone": "share that is bone", "found_tunnel": "found as tunnel",
               "found_kind": "kind", "found_is_joint_tunnel": "counted as joint tunnel", "marked_inside_found": "share of the marked volume inside the entry",
               "found_inside_marked": "share of the entry inside the marked volume", "dice": "Dice", "distance_to_nearest_opening": "distance to the nearest opening",
               "found_throat_diameter": "narrowest diameter of the entry", "found_length": "length of the entry"}
        h.append(R._table(mk[[c for c in lab if c in mk]], labels=lab, source="marked_tunnels.csv"))
        for k, f in figs.items():
            if k.startswith("marked_"):
                h.append(R._img(f))
        n += 1
    show = ["tunnel", "bone", "joint_distance", "sector", "opening_diameter", "throat_diameter", "mean_diameter", "length", "aspect", "angle_to_surface_normal",
            "centreline_length", "pore_diameter_local_thickness", "branches"]
    h.append(f"<h2>{n} · The joint tunnels</h2>" + (R._table(sel[[c for c in show if c in sel]], labels={k: v[0] for k, v in TABLE_LABELS.items()}, maxrows=300, source="tunnels.csv")
                                                     + "<p class='cols'><b>Columns.</b> " + "; ".join(f"<b>{TABLE_LABELS[c][0]}</b>: {TABLE_LABELS[c][1]}" for c in show if c in sel) + ".</p>"
                                                     if len(sel) else "<p>none</p>")); n += 1
    wins = table[table.window] if len(table) else table
    if len(wins):
        h.append("<details><summary>The windows</summary>" + R._table(wins[[c for c in show if c in wins]], labels={k: v[0] for k, v in TABLE_LABELS.items()}, maxrows=300, source="tunnels.csv") + "</details>")
    blind = table[table.blind_tunnel] if len(table) else table
    if len(blind):
        show_b = ["tunnel", "bone", "joint_distance", "sector", "opening_diameter", "median_diameter", "length", "aspect", "volume", "angle_to_surface_normal", "centreline_length"]
        h.append("<details open><summary>The blind tunnels</summary>" + R._table(blind[[c for c in show_b if c in blind]], labels={k: v[0] for k, v in TABLE_LABELS.items()}, maxrows=300, source="tunnels.csv")
                 + "<p class='cols'>For a blind tunnel, length / width is its depth divided by the diameter of its opening.</p></details>")
    rest = table[~table.selected & ~table.window & ~table.blind_tunnel] if len(table) else table
    if len(rest):
        show2 = ["tunnel", "bone", "kind", "reason", "joint_distance", "sector", "opening_diameter", "throat_diameter", "length"]
        h.append("<details><summary>Openings that are not counted, and why</summary>" + R._table(rest[[c for c in show2 if c in rest]], labels={k: v[0] for k, v in TABLE_LABELS.items()}, maxrows=300, source="tunnels.csv") + "</details>")
    k = int(getattr(sp["cfg"], "downsample", 1) or 1)
    h.append(f"<h2>{n} · Read with care</h2><ul>"
             f"<li><b>Resolution.</b> The analysed voxels are {vs:g} {unit}" + (f" (the scan was down-sampled ×{k})" if k > 1 else "")
             + f". A channel needs about {ds['min_diameter'] / vs:.0f} voxels across to be measured; narrower ones are listed as too narrow and not counted. "
             "Counts from scans of different resolution cannot be compared.</li>"
             "<li><b>The joint region is a distance, not anatomy.</b> It ends at a fixed distance from the joint end. Check in the figure above that this is where you want it "
             "(for example before the growth plate); the table gives the count for a region 20 % shorter and longer.</li>"
             f"<li><b>Openings wider than about {2 * sp['cfg'].vox(sp['cfg'].closing_radius) * vs:.0f} {unit}</b> are not sealed by the envelope of the main analysis (<code>closing_radius</code>); "
             "they are part of the outer surface, not tunnels. Large erosions are therefore not counted here.</li>"
             "<li><b>Length</b> is measured through the pore space on the voxel grid; it overestimates a straight distance by up to about 5 %.</li>"
             "<li>The entry is delimited by the shape of the pore space only. Whether a channel holds a vessel cannot be seen in a scan of the bone.</li></ul>")
    h.append("<p class='sub'>Method: " + R.methods_link("9") + ", section 9. Settings: " + H.escape(json.dumps({k: v for k, v in ds.items()})) + "</p></main></body></html>")
    (out / "tunnel_report.html").write_text("\n".join(h), encoding="utf-8")
    return str(out / "tunnel_report.html")


# ----------------------------------------------------------------------------- a whole study
STUDY_METRICS = ["n_tunnels", "tunnels_per_area", "throat_diameter_mean", "mean_diameter_mean", "length_mean", "volume_mean", "volume_total", "opening_fraction",
                 "n_windows", "windows_per_area", "window_diameter_mean", "n_perforations", "perforations_per_area", "perforated_fraction",
                 "n_blind_tunnels", "blind_tunnels_per_area", "blind_diameter_mean", "blind_length_mean", "blind_volume_total", "n_tunnels_all", "tunnels_all_per_area", "region_area"]


def overrides_from(cfg: Config) -> dict:
    """Tunnel settings that a settings file sets explicitly (they replace those stored with each specimen)."""
    names = ("region_length", "max_length", "end_factor", "widening_factor", "min_diameter", "min_aspect", "region_margin", "include_blind")
    d = Config()
    return {n: getattr(cfg, "tunnel_" + n) for n in names if getattr(cfg, "tunnel_" + n, None) is not None and getattr(cfg, "tunnel_" + n) != getattr(d, "tunnel_" + n)}


def _specimens(study):
    """(manifest table, study folder) for a study folder or a manifest file."""
    study = Path(study)
    man_f = study / "manifest_analysed.csv" if study.is_dir() else study
    if not man_f.exists():
        raise FileNotFoundError(f"{man_f} not found: give the folder of a study (with manifest_analysed.csv) or of one specimen (with run.json)")
    man = pd.read_csv(man_f)
    if "status" in man:
        man = man[man.status == "ok"]
    root = man_f.parent
    folders = []
    for r in man.itertuples():
        f = Path(str(getattr(r, "output_dir", "")))
        if not (f / "run.json").exists():
            f = root / "specimens" / str(r.specimen)
        folders.append(f)
    return man.assign(result_folder=folders), root


def run_study(study, group="condition", ref=None, other=None, margin_pct=10.0, force=False, progress=None, **over):
    """Joint tunnels of every specimen of a study, the table of all specimens, and the comparison of two conditions.

    A specimen is not repeated if its tunnels were computed with the same settings and program version.
    Returns a dict (summary, tunnels, tests, report)."""
    from . import study as ST
    man, root = _specimens(study)
    out = root / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    over = {k: v for k, v in over.items() if v is not None}
    S, T, infos = [], [], []
    for n, r in enumerate(man.to_dict("records")):
        folder = r["result_folder"]
        if progress:
            progress("tunnels", n, len(man), str(r["specimen"]))
        info_f = folder / FOLDER / "tunnels.json"
        done = None
        if info_f.exists() and not force:
            try:
                done = json.loads(info_f.read_text(encoding="utf-8"))
                sp_cfg = Config.from_dict(json.loads((folder / "run.json").read_text(encoding="utf-8"))["config"])
                sp_cfg.voxel_size = done["voxel_size"]
                want = describe_settings(settings_from(sp_cfg, **over), done["voxel_size"], done["unit"])
                same = done.get("bonecanalnet") == __version__ and json.dumps(done.get("settings"), sort_keys=True) == json.dumps(want, sort_keys=True) \
                    and (folder / FOLDER / "tunnels.csv").exists() and (folder / FOLDER / "tunnel_summary.csv").exists() \
                    and bool(done.get("network", True)) == bool(list((folder / "network").glob("*_skeleton_points.npz")))   # analysed in full since then: add the centre-line
                done = done if same else None
            except Exception:
                done = None
        if done is None:
            res = analyse_specimen(folder, **over)
            done = res["info"]
        else:
            log.info("joint tunnels %s: found with the same settings - not repeated", r["specimen"])
        s_ = pd.read_csv(folder / FOLDER / "tunnel_summary.csv")
        t_ = pd.read_csv(folder / FOLDER / "tunnels.csv")
        for d in (s_, t_):
            d["specimen"] = str(r["specimen"])
            if group in man.columns:
                d.insert(1, group, r[group])
        S.append(s_); T.append(t_); infos.append(done)
    if progress:
        progress("tunnels", len(man), len(man), "")
    summary = pd.concat(S, ignore_index=True)
    tunnels = pd.concat(T, ignore_index=True)
    summary.to_csv(out / "specimen_summary.csv", index=False)
    tunnels.to_csv(out / "all_tunnels.csv", index=False)
    # all specimens must have been treated alike
    sets = {json.dumps(i["settings"], sort_keys=True) for i in infos}
    vox = sorted({round(float(i["voxel_size"]), 6) for i in infos})
    checks = []
    if len(sets) > 1:
        checks.append("The specimens were analysed with different tunnel settings; repeat with --force.")
    if len(vox) > 1:
        checks.append(f"The specimens have different voxel sizes ({', '.join(f'{v:g}' for v in vox)} {infos[0]['unit']}): narrow tunnels are resolved in some and not in others, "
                      "so counts and sizes cannot be compared.")
    res = {"summary": summary, "tunnels": tunnels, "tests": None, "checks": checks, "out": out, "group": group, "infos": infos, "ref": None, "other": None,
           "folders": {str(r["specimen"]): Path(r["result_folder"]) for r in man.to_dict("records")}}
    try:
        res["n_sectors"] = int(json.loads((Path(man.result_folder.iloc[0]) / "run.json").read_text(encoding="utf-8"))["config"].get("n_sectors", 8))
    except Exception:
        res["n_sectors"] = 8
    if group in summary.columns:
        levels = list(pd.unique(summary[group]))
        ref = str(ref) if ref is not None else (str(levels[0]) if levels else None)
        others = [str(l) for l in levels if str(l) != ref]
        other = str(other) if other is not None else (others[0] if len(others) == 1 else None)
        res["ref"], res["other"] = ref, other
        summary[group] = summary[group].astype(str)
        if other is not None:
            n_ref = summary[summary[group] == ref].specimen.nunique()
            n_other = summary[summary[group] == other].specimen.nunique()
            res["n_ref"], res["n_other"] = n_ref, n_other
            if min(n_ref, n_other) >= 2:
                tests = ST.specimen_tests(summary[summary[group].isin([ref, other])], group, ref, other, metrics=STUDY_METRICS, margin_pct=margin_pct)
                if len(tests):
                    tests["label"] = tests.metric.map(lambda m: SUMMARY_COLUMNS.get(m, (m,))[0])
                    tests.to_csv(out / "tunnel_tests.csv", index=False)
                res["tests"] = tests
    try:                                                   # where the tunnels are, one report per condition, 3D maps
        from . import tunnelstudy as TS
        TS.run(res)
    except Exception as e:
        log.exception("joint tunnels: positions and condition reports failed: %s", e)
    try:
        res["report"] = write_study_report(res, margin_pct)
    except Exception as e:
        log.exception("joint tunnels: study report failed: %s", e)
    return res


def study_figure(res, path):
    """Every specimen as one dot, by condition, for the main tunnel descriptors."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import plots as PL
    S, g = res["summary"], res["group"]
    unit, au = res["infos"][0]["unit"], res["infos"][0]["area_unit"]
    metrics = [("n_tunnels", "joint tunnels"), ("tunnels_per_area", f"joint tunnels per {au}"), ("throat_diameter_mean", f"narrowest diameter ({unit})"),
               ("length_mean", f"length of the entry ({unit})"), ("n_windows", "windows"), ("perforated_fraction", "perforated share of the\njoint surface (per mille)")]
    bones = [b for b in pd.unique(S.bone)]
    levels = [res["ref"]] + [l for l in pd.unique(S[g].astype(str)) if l != res["ref"]] if g in S else ["all specimens"]
    cols = [PL.SERIES[0], PL.SERIES[1], PL.SERIES[2], PL.SERIES[3]]
    fig, axs = plt.subplots(len(bones), len(metrics), figsize=(3.0 * len(metrics), 2.6 * len(bones)), squeeze=False)
    rng = np.random.default_rng(0)
    for i, b in enumerate(bones):
        for j, (m, lab) in enumerate(metrics):
            ax = axs[i, j]
            for k, lv in enumerate(levels):
                d = S[(S.bone == b) & ((S[g].astype(str) == lv) if g in S else True)][m].dropna()
                ax.plot(k + rng.uniform(-0.12, 0.12, len(d)), d, "o", ms=5, color=cols[k % 4], alpha=0.85)
                if len(d):
                    ax.plot([k - 0.25, k + 0.25], [d.mean()] * 2, color=PL.INK, lw=1.6)
            ax.set_xticks(range(len(levels))); ax.set_xticklabels(levels if i == len(bones) - 1 else [""] * len(levels))
            ax.set_xlim(-0.6, len(levels) - 0.4); ax.set_ylim(0, None)
            if i == 0:
                ax.set_title(lab, fontsize=9)
            if j == 0:
                ax.set_ylabel("whole specimen" if b == "all" else b, fontsize=9, weight="bold")
    fig.suptitle("One dot per specimen; bar = mean", fontsize=9, x=0.01, ha="left")
    return PL._save(fig, Path(path))


def write_study_report(res, margin_pct=10.0):
    import html as H
    from math import comb
    from . import report as R, studyreport as SR
    S, g, out, tests = res["summary"], res["group"], res["out"], res["tests"]
    info = res["infos"][0]
    unit, au = info["unit"], info["area_unit"]
    ref, other = res["ref"], res["other"]
    title = f"Joint tunnels: {other} vs. {ref}" if other else "Joint tunnels of the study"
    n_sp = S.specimen.nunique()
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{H.escape(title)}</title><style>{R.CSS} li{{margin:5px 0}} "
         ".key{background:#fff;border:1px solid #e3e3e3;border-left:4px solid #257de0;padding:8px 16px;margin:10px 0}</style></head><body><main>",
         f"<h1>{H.escape(title)}</h1><div class='sub'>{n_sp} specimens · channels that enter the bone through its surface at the joint · lengths in {unit} · "
         "additional analysis; the results of the main analysis are not changed</div>"]
    items = []
    if tests is not None and len(tests):
        for bone in ["all"] + [b for b in pd.unique(tests.bone) if b != "all"]:
            tb = tests[tests.bone == bone]
            if not len(tb):
                continue
            name = "Whole specimen" if bone == "all" else bone.capitalize()
            sig = tb[tb.verdict.str.startswith("different")]
            c = tb[tb.metric == "n_tunnels"]
            lead = ""
            if len(c):
                c = c.iloc[0]
                lead = f"{c[f'mean_{ref}']:.1f} joint tunnels per specimen in {H.escape(ref)} and {c[f'mean_{other}']:.1f} in {H.escape(other)} ({c.diff_pct:+.0f} %, 95 % interval {c.ci_lo_pct:+.0f} to {c.ci_hi_pct:+.0f} %). "
            if len(sig):
                items.append(f"<b>{name}:</b> {lead}Different after correction: " + "; ".join(f"{r.label.lower()} {r.diff_pct:+.0f} % ({r.ci_lo_pct:+.0f} to {r.ci_hi_pct:+.0f} %)" for r in sig.itertuples()) + ".")
            else:
                items.append(f"<b>{name}:</b> {lead}No descriptor of the joint tunnels differs between the conditions after correction.")
            sim = tb[tb.verdict == "similar"]
            if len(sim):
                items.append(f"{name}: shown to be the same within ±{margin_pct:g} %: " + ", ".join(x.lower() for x in sim.label) + ".")
    elif other and min(res.get("n_ref", 0), res.get("n_other", 0)) < 2:
        items.append(f"No test: at least two specimens per condition are needed ({H.escape(str(ref))}: {res.get('n_ref', 0)}, {H.escape(str(other))}: {res.get('n_other', 0)}). The values of every specimen are listed below.")
    else:
        for r in S[S.bone == "all"].itertuples():
            items.append(f"<b>{H.escape(str(r.specimen))}:</b> {r.n_tunnels} joint tunnels ({r.tunnels_per_area:.1f} per {au}).")
    h.append("<h2 id='key'>1 · Key findings</h2><div class='key'><ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul></div>")
    cautions = list(res["checks"])
    if other and res.get("n_ref") and res.get("n_other"):
        nl = comb(res["n_ref"] + res["n_other"], res["n_ref"])
        pmin = (2.0 if res["n_ref"] == res["n_other"] else 1.0) / nl
        if pmin > 0.05:
            cautions.append(f"With {res['n_ref']} and {res['n_other']} specimens no permutation test can give p below {pmin:.2f}: nothing can reach 0.05. Read the sizes of the differences and their intervals.")
        elif pmin > 0.005:
            cautions.append(f"With {res['n_ref']} and {res['n_other']} specimens the smallest possible p-value is {pmin:.3f}; only large, consistent differences can be significant after correction.")
    cautions.append("A count of tunnels depends on where the joint region ends and on what the scan resolves. The specimen table gives the count for a region 20 % shorter and longer; "
                    "if the conclusion changes with it, it is not robust.")
    cautions.append("A specimen with few tunnels gives uncertain mean sizes; with no tunnel it has none and drops out of the size comparisons (column n).")
    h.append("<h3>Read with care</h3><ul>" + "".join(f"<li>{H.escape(c)}</li>" for c in cautions) + "</ul>")
    fig = study_figure(res, out / "figures" / "tunnels_by_condition.png")
    h.append("<h2>2 · Every specimen</h2>" + R._img(fig))
    if tests is not None and len(tests):
        h.append("<h2>3 · Comparison of the conditions</h2><p class='sub'>Each specimen counts once. Permutation test on the difference of the means, effect size, bootstrap "
                 "interval, and correction for the number of descriptors of a bone (Benjamini–Hochberg), exactly as for the descriptors of the main analysis.</p>"
                 + SR._tabx(tests.drop(columns=["p_welch"], errors="ignore").sort_values(["bone", "p"]), ref, other, maxrows=80, source="tunnel_tests.csv"))
    show = ["specimen"] + ([g] if g in S else []) + ["bone", "n_tunnels", "n_windows", "region_area", "tunnels_per_area", "perforated_fraction", "throat_diameter_mean", "length_mean", "volume_total",
                                                       "n_through_below_resolution", "n_blind", "n_tunnels_region_minus_20pct", "n_tunnels_region_plus_20pct"]
    labels = {"n_tunnels": "joint tunnels", "n_windows": "windows", "region_area": f"joint surface ({au})", "tunnels_per_area": f"tunnels per {au}",
              "perforated_fraction": "perforated share of the surface (per mille)", "opening_fraction": "share of the surface (per mille)",
              "throat_diameter_mean": "narrowest diameter, mean", "length_mean": "length, mean", "volume_total": f"total volume ({unit}³)",
              "n_through_below_resolution": "too narrow to resolve", "n_blind": "ending in bone", "n_tunnels_region_minus_20pct": "count, region 20 % shorter",
              "n_tunnels_region_plus_20pct": "count, region 20 % longer"}
    # ---- where the tunnels are (tunnelstudy.py)
    sec = 4
    pos, geo = res.get("positions"), res.get("geometry") or {}
    if pos is not None and len(pos):
        from .tunnelstudy import KINDS as TK, LEVELS as TL, N_AXIAL
        parts = [f"<p class='sub'>The joint region of each bone is divided into {N_AXIAL} bands along the bone and into sectors around it. For every specimen the "
                 "tunnels in each cell are counted; the maps show the mean number per specimen. Rings: every tunnel of every specimen.</p>"]
        for kind, f in (res.get("position_figures") or {}).items():
            parts.append(f"<h3>{TK[kind][1].capitalize()}</h3>" + R._img(f))
        if "p_fwe_all" in pos:
            firm = pos[pos.p_fwe_all < 0.05]
            lead = pos[(pos.p_fwe < 0.05) & ~(pos.p_fwe_all < 0.05)]
            say = lambda r: (f"{H.escape(TK[r.kind][1])} of the {H.escape(r.bone)}, " + (f"{r['from']:.0f}–{r['to']:.0f} {unit} from the joint end" if r.level != "sector" else "")
                             + (", " if r.level == "map" else "") + (H.escape(str(r.sector)) if r.level != "axial" else "")
                             + f": {r[f'mean_{ref}']:.2f} per specimen in {H.escape(ref)}, {r[f'mean_{other}']:.2f} in {H.escape(other)}")
            txt = []
            if len(firm):
                txt.append("<b>Different after correction for all cells and all maps:</b><ul>" + "".join(f"<li>{say(r)} (corrected p = {r.p_fwe_all:.3f})</li>" for _, r in firm.iterrows()) + "</ul>")
            else:
                txt.append("<b>No cell differs between the conditions after correction for all cells and all maps.</b>")
            if len(lead):
                txt.append("Significant within their own map only (a lead, not a finding):<ul>" + "".join(f"<li>{say(r)} (p within the map = {r.p_fwe:.3f})</li>" for _, r in lead.iterrows()) + "</ul>")
            pm = float(pos.p_min.dropna().iloc[0]) if pos.p_min.notna().any() else np.nan
            txt.append(f"<p class='cols'>Test: for each cell, the difference of the mean number per specimen, with the condition labels of the specimens permuted "
                       f"({int(pos.n_permutations.dropna().iloc[0]) if pos.n_permutations.notna().any() else 0} relabellings; smallest possible p = {pm:.3g}). "
                       "<b>p within the map</b> is corrected for all cells of one map (largest statistic over the cells); <b>corrected p</b> also for the "
                       f"{int(pos.n_maps.iloc[0])} maps examined (bones × kinds × along / around / both). A cell holds a fraction of a tunnel on average, so only a strong and "
                       "consistent difference can be significant: an empty result is not evidence that the positions are the same. Table: <code>tunnel_position_tests.csv</code>.</p>")
            parts += txt
        if any(not g_["anatomical"] for g_ in geo.values()):
            parts.append("<p><b>Sides of the bone.</b> In at least one specimen the front, back and sides of a bone were not recognised. For that bone only the bands along the bone are compared.</p>")
        if res.get("map_3d"):
            parts.append(f"<p>In 3D: <a href='{Path(res['map_3d']).name}'><b>{Path(res['map_3d']).name}</b></a> – the joint region on the bone of one specimen, coloured by the difference, "
                         "with the openings of all specimens of both conditions.</p>")
        h.append(f"<h2 id='where'>{sec} · Where the tunnels are</h2>" + "".join(parts)); sec += 1
    cr = res.get("condition_reports") or {}
    if cr:
        h.append(f"<h2>{sec} · Each condition</h2><ul>" + "".join(
            f"<li><a href='{Path(f).parent.name}/{Path(f).name}'><b>{H.escape(str(lv))}</b></a>: its tunnels in numbers, where they are, and its specimens</li>" for lv, f in cr.items()) + "</ul>"); sec += 1
    h.append(f"<h2>{sec} · Specimens</h2>" + R._table(S[[c for c in show if c in S]].sort_values(["bone"] + ([g] if g in S else []) + ["specimen"]), labels=labels, maxrows=400, source="specimen_summary.csv")
             + "<p class='cols'>Each specimen has its own report with figures and the 3D view: <code>specimens/&lt;name&gt;/joint_tunnels/tunnel_report.html</code>. "
               "All tunnels of all specimens: <code>all_tunnels.csv</code>.</p>")
    rl = ", ".join(f"{k}: {v:.0f} {unit}" for k, v in info["settings"]["region_length"].items())
    h.append(f"<h2 id='method'>{sec + 1} · Method in brief</h2><p>From every opening of the pore space on the outer bone surface within the joint region ({H.escape(rl)} from the joint end), the pore space "
             "is followed inward and its cross-section measured at every depth. The entry of a tunnel is the stretch from the surface to where the cross-section exceeds "
             f"{info['settings']['end_factor']:g} times the narrowest one, provided it then reaches {info['settings']['widening_factor']:g} times. Counted are entries that open into a wider "
             f"space and are at least {info['settings']['min_diameter']:.0f} {unit} wide at their narrowest point: as tunnels if they are at least {info['settings']['min_aspect']:g} times as long as wide, "
             "as windows if shorter. Full description: " + R.methods_link("9") + ", section 9.</p></main></body></html>")
    page = "\n".join(h)
    (out / "tunnel_comparison.html").write_text(page, encoding="utf-8")
    return str(out / "tunnel_comparison.html")


def run(folder, **kw):
    """One specimen (folder with run.json) or a whole study (folder with manifest_analysed.csv)."""
    folder = Path(folder)
    if (folder / "run.json").exists():
        for k in ("group", "ref", "other", "margin_pct", "force", "progress"):
            kw.pop(k, None)
        return analyse_specimen(folder, **{k: v for k, v in kw.items() if v is not None})
    kw.pop("marked", None)
    return run_study(folder, **kw)
