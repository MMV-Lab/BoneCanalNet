"""Regional descriptors on a grid that is anchored to the anatomy.

To compare *where* in a bone two groups differ, every specimen must be cut
into the same regions.  Each bone is divided along three anatomical
coordinates:

* distance from the joint-side end of the bone, along its long axis
  (``region_axial_step``, physical units - not a fraction of the bone length,
  because the scan usually cuts the shaft at an arbitrary place);
* angular sector around the long axis, counted from an anatomical reference
  direction (knee: anterior from the patella, lateral from the fibula);
* zone: "outer" = within ``region_shell_depth`` of the outer surface
  (cortical shell, subchondral bone), "inner" = deeper.

The table written per specimen holds sums, so that any coarser grouping
(all sectors, both zones) can be formed later without bias.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .segment import BONE, CANAL, EXTERIOR, MACRO, OTHER

log = logging.getLogger("bonecanalnet")

SECTOR_NAMES_8 = ["anterior", "anterolateral", "lateral", "posterolateral", "posterior", "posteromedial", "medial", "anteromedial"]
SECTOR_NAMES_4 = ["anterior", "lateral", "posterior", "medial"]
ZONES = ["inner", "outer"]

# descriptor -> (label, numerator column, denominator column, plain-language meaning)
DESCRIPTORS = {
    "bone_fraction": ("Bone volume fraction (BV/TV)", "bone_n", "n", "share of the tissue volume that is bone"),
    "porosity": ("Porosity of the pore network", "pore_n", "n", "share of the tissue volume that is connected pore space"),
    "pore_diameter": ("Pore diameter", "pd_sum", "pore_n", "mean width of the pore space (trabecular separation)"),
    "bone_thickness": ("Bone thickness", "bt_sum", "bt_n", "mean thickness of trabeculae and cortex"),
    "length_density": ("Pore-network length density", "net_len", "vol", "length of pore channels per tissue volume"),
    "junction_density": ("Junction density", "junctions", "vol", "branching points of the pore network per tissue volume"),
}


def sector_labels(n, quality):
    if quality == "anatomical" and n == 8:
        return SECTOR_NAMES_8
    if quality == "anatomical" and n == 4:
        return SECTOR_NAMES_4
    return [f"sector {i + 1}" for i in range(n)]


def sector_index(angle, n):
    """Sector of an angle in degrees; sector 0 is centred on the reference direction."""
    w = 360.0 / n
    return (np.floor(((np.asarray(angle, float) + w / 2) % 360.0) / w)).astype(np.int32) % n


def measure(comp, lt, frame, roi, cfg, dp_c, s_c, bth, pts, nd):
    """Regional sums for one bone.

    ``bth``: (positions, values) of the bone-thickness sample; ``pts``: skeleton
    points; ``nd``: node table.  Returns a DataFrame (one row per zone, axial
    bin and sector)."""
    vs = cfg.voxel_size
    v3 = vs ** 3
    step = max(cfg.vox(cfg.region_axial_step), 1.0)
    shell = cfg.vox(cfg.region_shell_depth)
    ns = int(cfg.n_sectors)
    off = np.array([s_.start for s_ in roi.bbox])
    tiv = float(np.count_nonzero((comp != EXTERIOR) & (comp != OTHER) & (comp != MACRO)))
    st_ = int(max(1, np.ceil((tiv / 4e6) ** (1 / 3))))

    def coords_of(local):
        """axial bin, sector, zone of local voxel coordinates (n,3)."""
        g = np.asarray(local, float) + off
        d = frame.joint_distance(g)
        _, _, _, _, ang, _ = frame.local(g)
        c = np.minimum(np.asarray(local).astype(np.int64) // s_c, np.array(dp_c.shape) - 1)
        c = np.maximum(c, 0)
        depth = dp_c[c[:, 0], c[:, 1], c[:, 2]]
        return np.floor(d / step).astype(np.int64), sector_index(ang, ns), (depth <= shell).astype(np.int64)

    lat = comp[::st_, ::st_, ::st_]
    tissue = (lat != EXTERIOR) & (lat != OTHER) & (lat != MACRO)
    pos = np.argwhere(tissue) * st_
    if not len(pos):
        return pd.DataFrame()
    lab = lat[tissue]
    ax, sec, zone = coords_of(pos)
    nax = int(ax.max()) + 1
    key = (zone * nax + np.clip(ax, 0, nax - 1)) * ns + sec
    size = 2 * nax * ns
    cnt = lambda k, w=None: np.bincount(k, weights=w, minlength=size)[:size]
    out = {"n": cnt(key), "bone_n": cnt(key, (lab == BONE).astype(float)), "pore_n": cnt(key, (lab == CANAL).astype(float))}
    out["vol"] = out["n"] * st_ ** 3 * v3
    pm = lab == CANAL
    pd_val = 2.0 * lt.at(pos[pm]) * vs if pm.any() else np.zeros(0)
    okp = pd_val > 0
    out["pd_sum"] = cnt(key[pm][okp], pd_val[okp])
    out["pore_n"] = np.maximum(cnt(key[pm][okp]), 0)          # pore voxels with a diameter (consistent with pd_sum)
    out["pore_all_n"] = cnt(key, pm.astype(float))
    out["bt_sum"] = np.zeros(size); out["bt_n"] = np.zeros(size)
    if bth is not None and len(bth[0]):
        a2, s2, z2 = coords_of(bth[0])
        k2 = (z2 * nax + np.clip(a2, 0, nax - 1)) * ns + s2
        out["bt_sum"] = cnt(k2, bth[1].astype(float)); out["bt_n"] = cnt(k2)
    out["net_len"] = np.zeros(size); out["junctions"] = np.zeros(size)
    if pts and len(pts.get("coords", [])):
        loc = pts["coords"].astype(np.float64) / vs - off
        a3, s3, z3 = coords_of(loc)
        k3 = (z3 * nax + np.clip(a3, 0, nax - 1)) * ns + s3
        out["net_len"] = cnt(k3, pts["dl"].astype(float))
    if nd is not None and len(nd):
        j = nd[nd.kind == "junction"]
        if len(j):
            loc = j[["z", "y", "x"]].values / vs - off
            a4, s4, z4 = coords_of(loc)
            out["junctions"] = cnt((z4 * nax + np.clip(a4, 0, nax - 1)) * ns + s4)
    idx = np.arange(size)
    df = pd.DataFrame({"bone": roi.name, "zone": np.array(ZONES)[idx // (nax * ns)], "ax": (idx // ns) % nax, "sector": idx % ns, **out})
    # porosity uses all pore voxels; pore diameter only those with a measured diameter
    df["pore_dn"] = df.pop("pore_n")
    df["pore_n"] = df.pop("pore_all_n")
    df["ax_lo"] = df.ax * step * vs
    df["ax_hi"] = (df.ax + 1) * step * vs
    return df[df.n > 0].reset_index(drop=True)


def surface(comp_coarse, stride, frame, roi, cfg, target=90):
    """Envelope surface of the bone with the anatomical coordinates of every
    vertex - the canvas on which regional results are painted."""
    from .viz3d import _surface
    off = [s.start for s in roi.bbox]
    sf = _surface((comp_coarse > 0) & (comp_coarse != OTHER), off, 1.0, target=target, stride=stride)
    if sf is None:
        return None
    v, f = sf                                               # voxel coordinates (z, y, x)
    d = frame.joint_distance(v)
    _, _, _, _, ang, _ = frame.local(v)
    return {"verts": (v * cfg.voxel_size).astype(np.float32), "faces": f.astype(np.int32),
            "joint_distance": (d * cfg.voxel_size).astype(np.float32), "sector_angle": ang.astype(np.float32)}


DESC_COLS = {"pore_diameter": ("pd_sum", "pore_dn")}


def derive(df: pd.DataFrame, by) -> pd.DataFrame:
    """Aggregate regional sums over ``by`` and compute the descriptors."""
    cols = ["n", "vol", "bone_n", "pore_n", "pore_dn", "pd_sum", "bt_sum", "bt_n", "net_len", "junctions"]
    g = df.groupby(by, observed=True)[cols].sum().reset_index()
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, (_, num, den, _) in DESCRIPTORS.items():
            num, den = DESC_COLS.get(k, (num, den))
            g[k] = np.where(g[den] > 0, g[num] / g[den], np.nan)
    return g
