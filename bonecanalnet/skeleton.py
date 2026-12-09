"""Skeleton graph of the pore network (scikit-image thinning + skan).

Steps
  1. mouths: openings of the pore space onto the exterior (and onto the macro
     void, if one is separated), found directly on the voxels
  2. topology-preserving 3D thinning (Lee et al. 1994) of the pore mask,
     anchored at every mouth (optionally TEASAR via kimimaro)
  3. skeleton -> graph with ``skan`` (Nunez-Iglesias et al. 2018).  The voxel
     adjacency is assembled sparsely from the skeleton coordinates, so no
     full-size index volumes are needed (a 5*10^8-voxel bounding box would
     otherwise cost several 8-byte volumes)
  4. pruning of spurious terminal twigs (shorter than ``prune_factor`` x the
     pore radius at their junction), protecting twigs that end at a mouth,
     and merging of junction clusters
  5. per-branch geometry: sub-voxel-smoothed length, chord, tortuosity,
     radius statistics from the local thickness, hydraulic resistance,
     orientation (phi/theta) in the bone frame, depth below the surface
  6. node table: junctions, blind ends, periosteal and endosteal openings
"""
from __future__ import annotations

import logging

import cc3d
import numpy as np
import pandas as pd
import skan
from scipy import sparse

from .backend import _shift_max, _OFF
from .orientation import BoneFrame, classify
from .segment import CANAL, MACRO, EXTERIOR

log = logging.getLogger("bonecanalnet")

BRANCH_TYPES = {0: "isolated", 1: "terminal", 2: "link", 3: "cycle"}
_NB26 = _OFF[1] + _OFF[2] + _OFF[3]
_HALF13 = [o for o in _NB26 if o > (0, 0, 0)]


# --------------------------------------------------------------------------- mouths
def find_mouths(comp: np.ndarray, roi, cfg, be):
    """Openings of the pore space onto the periosteal surface (exterior) and
    onto the macro void (endosteal surface), found directly on the voxels.

    A mouth is a 26-connected patch of pore voxels adjacent to the exterior /
    macro void.  Returns a table (one row per mouth), the mouth voxels with
    their side, and short outward "whiskers" used to anchor the thinning."""
    canal = comp == CANAL
    rows, whiskers, vox, side_of = [], [], [], []
    shape = np.array(comp.shape)
    off = np.array([s.start for s in roi.bbox], float)
    min_area = cfg.vox(cfg.min_opening_size) ** 2
    for side, lab in (("periosteal", EXTERIOR), ("endosteal", MACRO)):
        target = comp == lab
        if not target.any():
            continue
        m = _shift_max(np, target.view(np.uint8), _NB26).view(bool)
        m &= canal
        if not m.any():
            continue
        L, n = be.label(m, 26)
        pos = np.argwhere(m)
        del m
        l = np.asarray(L[pos[:, 0], pos[:, 1], pos[:, 2]])
        be.release(L)
        del L
        order = np.argsort(l, kind="stable")
        pos, l = pos[order], l[order]
        starts = np.r_[0, np.flatnonzero(np.diff(l)) + 1, len(l)]
        for a, b in zip(starts[:-1], starts[1:]):
            pts = pos[a:b]
            if len(pts) < min_area:
                continue
            c = pts.mean(0)
            seed = pts[np.argmin(((pts - c) ** 2).sum(1))]
            # outward direction: towards the neighbouring target voxels
            lo, hi = np.maximum(seed - 3, 0), np.minimum(seed + 4, shape)
            win = comp[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            tv = np.argwhere(win == lab) + lo
            cv = np.argwhere(win == CANAL) + lo
            d = tv.mean(0) - cv.mean(0)
            nrm = np.linalg.norm(d)
            d = d / nrm if nrm > 1e-6 else np.zeros(3)
            # walk outwards: skip voxels still inside the pore, then take up to
            # four voxels of the target phase
            w = []
            if nrm > 1e-6:
                for k in range(1, 9):
                    v = tuple(np.round(seed + d * k).astype(int))
                    if min(v) < 0 or np.any(np.array(v) >= shape):
                        break
                    if not w and comp[v] == CANAL:
                        continue
                    if comp[v] != lab:
                        break
                    w.append(v)
                    if len(w) == 4:
                        break
            w = np.array(w, int).reshape(-1, 3)
            whiskers.append(w)
            vox.append(pts); side_of.append(np.full(len(pts), 1 if side == "periosteal" else 2, np.int8))
            rows.append({"bone": roi.name, "side": side, "area_vox": len(pts),
                         "z": (c[0] + off[0]) * cfg.voxel_size, "y": (c[1] + off[1]) * cfg.voxel_size,
                         "x": (c[2] + off[2]) * cfg.voxel_size,
                         "equiv_diameter": 2 * np.sqrt(len(pts) / np.pi) * cfg.voxel_size})
        del target
    mouths = pd.DataFrame(rows)
    mv = np.vstack(vox) if vox else np.empty((0, 3), int)
    ms = np.concatenate(side_of) if side_of else np.empty(0, np.int8)
    wk = np.vstack([w for w in whiskers if len(w)]) if any(len(w) for w in whiskers) else np.empty((0, 3), int)
    return mouths, mv, ms, wk


# -------------------------------------------------------------------------- thinning
def thin(comp: np.ndarray, cfg, be, whiskers=None) -> np.ndarray:
    """Coordinates (n,3) of the one-voxel-wide medial skeleton of the pore network.

    ``whiskers``: voxels of short lines leaving the pore space at each mouth.
    They anchor the skeleton so that it runs right up to every opening (plain
    thinning retracts by one radius and misses short side openings); they are
    removed again after thinning."""
    work = comp == CANAL
    if not work.any():
        return np.empty((0, 3), np.int64)
    if whiskers is not None and len(whiskers):
        work[whiskers[:, 0], whiskers[:, 1], whiskers[:, 2]] = True
    pos = [np.nonzero(work.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
    sl = tuple(slice(max(p.min() - 2, 0), p.max() + 3) for p in pos)
    sub = work[sl]
    if cfg.presmooth:
        # fill bone specks completely enclosed in a pore: they would otherwise
        # produce closed skeleton shells
        lab, n = be.label(~sub, 6)
        if n > 1:
            small = cc3d.statistics(lab)["voxel_counts"] <= 8
            small[0] = False
            if small.any():
                sub |= small[lab]
        be.release(lab)
        del lab
    if cfg.skeleton_method == "kimimaro":
        sk = _thin_teasar(sub, cfg)
    else:
        from skimage.morphology import skeletonize
        sk = skeletonize(sub)
    del work, sub
    coords = np.argwhere(sk)
    del sk
    coords += np.array([s.start for s in sl])
    keep = comp[coords[:, 0], coords[:, 1], coords[:, 2]] == CANAL      # drop whiskers / filled specks
    return coords[keep]


def _thin_teasar(mask, cfg):
    """TEASAR centre-lines (kimimaro), rasterised back to a voxel skeleton.
    TEASAR yields trees: loops of the network are not represented."""
    import kimimaro
    lab = cc3d.connected_components(mask, connectivity=26)
    skels = kimimaro.skeletonize(lab, teasar_params={"scale": 1.5, "const": 4, "pdrf_scale": 100000,
                                                     "pdrf_exponent": 4},
                                 dust_threshold=int(cfg.vox3(cfg.min_pore_volume)), anisotropy=(1, 1, 1),
                                 fix_branching=True, fix_borders=True, progress=False,
                                 parallel=1)
    out = np.zeros(mask.shape, bool)
    for s in skels.values():
        v = s.vertices
        for a, b in s.edges:
            n = int(np.ceil(np.abs(v[b] - v[a]).max())) + 1
            p = np.round(v[a] + (v[b] - v[a]) * np.linspace(0, 1, n)[:, None]).astype(int)
            out[p[:, 0], p[:, 1], p[:, 2]] = True
    from skimage.morphology import skeletonize
    return skeletonize(out).astype(bool)


# ------------------------------------------------------------ sparse skan skeleton
def pixel_graph(coords, shape):
    """26-neighbour adjacency (CSR, weights = Euclidean distances) of skeleton
    voxels given by their coordinates (must be in C order, as from argwhere)."""
    coords = np.asarray(coords, np.int64)
    n = len(coords)
    shape = np.asarray(shape, np.int64)
    flat = (coords[:, 0] * shape[1] + coords[:, 1]) * shape[2] + coords[:, 2]
    rows, cols, data = [], [], []
    for off in _HALF13:
        o = np.asarray(off, np.int64)
        nb = coords + o
        ok = np.all((nb >= 0) & (nb < shape), axis=1)
        nbflat = (nb[:, 0] * shape[1] + nb[:, 1]) * shape[2] + nb[:, 2]
        pos = np.searchsorted(flat, nbflat)
        pos[pos >= n] = n - 1
        ok &= flat[pos] == nbflat
        i = np.flatnonzero(ok)
        j = pos[ok]
        d = np.full(len(i), np.sqrt(float((o ** 2).sum())))
        rows += [i, j]; cols += [j, i]; data += [d, d]
    g = sparse.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return g


def sparse_skeleton(coords, values, shape):
    """``skan.Skeleton`` built from skeleton coordinates instead of an image."""
    from skan import csr
    g = csr._mst_junctions(pixel_graph(coords, shape))
    g = sparse.csr_matrix(g)
    g.sort_indices()
    pg = csr.PathGraph.from_graph(adj=g, node_coordinates=np.asarray(coords, float),
                                  node_values=np.asarray(values, float), spacing=1)
    return skan.Skeleton.from_path_graph(pg)


# ------------------------------------------------------------------ path utilities
def _path_arrays(skel: skan.Skeleton):
    """Concatenated pixel ids of all paths and the CSR row pointer."""
    return np.asarray(skel.paths.indices), np.asarray(skel.paths.indptr)


def _smooth_paths(P, indptr, window=2, n_iter=2):
    """Moving-average smoothing of path coordinates with fixed end points
    (removes the staircase bias of voxel paths before measuring lengths)."""
    P = P.copy()
    n = len(P)
    pid = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    a, b = indptr[:-1][pid], indptr[1:][pid] - 1
    g = np.arange(n)
    fixed = (g == a) | (g == b)
    for _ in range(n_iter):
        acc = np.zeros_like(P)
        cnt = np.zeros(n)
        for k in range(-window, window + 1):
            j = g + k
            ok = (j >= a) & (j <= b)
            acc[ok] += P[j[ok]]
            cnt[ok] += 1
        Q = acc / cnt[:, None]
        Q[fixed] = P[fixed]
        P = Q
    return P, pid, a, b


def _reduce(vals, indptr, fn):
    return fn.reduceat(vals, indptr[:-1])


def _opening_type(coords, mouth_vox, mouth_side, tol=2.5):
    """0 blind, 1 periosteal, 2 endosteal: a skeleton tip is an opening if it
    lies on (within ``tol`` voxels of) a mouth of the pore space."""
    out = np.zeros(len(coords), np.int8)
    if len(mouth_vox) == 0 or len(coords) == 0:
        return out
    from scipy.spatial import cKDTree
    d, i = cKDTree(mouth_vox).query(coords, k=1, distance_upper_bound=tol)
    ok = np.isfinite(d)
    out[ok] = mouth_side[i[ok]]
    return out


def build(coords, shape, radius_at, depth_at, frame: BoneFrame, roi, cfg, mouth_vox=None, mouth_side=None):
    """Skeleton voxels -> pruned skan skeleton -> branch & node tables.

    ``coords``     (n,3) integer skeleton voxels in the bone's bounding box
    ``radius_at``  callable: voxel coordinates -> local pore radius (voxels)
    ``depth_at``   callable: voxel coordinates -> (distance to the outer
                   surface, distance to the macro void or NaN), in voxels
    """
    vs = cfg.voxel_size
    bias = cfg.edt_bias
    if len(coords) == 0:
        return None, pd.DataFrame(), pd.DataFrame(), {}, {}
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))      # C order
    coords = np.asarray(coords, np.int64)[order]
    values = np.maximum(radius_at(coords), 0.5).astype(np.float64)
    info = {"skeleton_voxels_raw": int(len(coords))}
    if mouth_vox is None:
        mouth_vox, mouth_side = np.empty((0, 3), int), np.empty(0, np.int8)
    alive = np.ones(len(coords), bool)
    n_pruned_total = 0
    for it in range(cfg.prune_iterations + 1):
        cur = np.flatnonzero(alive)
        sk = sparse_skeleton(coords[cur], values[cur], shape)
        if it == cfg.prune_iterations:
            break
        idx, indptr = _path_arrays(sk)
        deg = np.asarray(sk.degrees)
        first, last = idx[indptr[:-1]], idx[indptr[1:] - 1]
        d0, d1 = deg[first], deg[last]
        terminal = (d0 == 1) ^ (d1 == 1)
        terminal &= (d0 > 2) | (d1 > 2)
        if not terminal.any():
            break
        length = np.asarray(sk.path_lengths())
        tip = np.where(d0 == 1, first, last)
        junc = np.where(d0 == 1, last, first)
        rj = values[cur][junc] - bias
        cand = terminal & (length < np.maximum(cfg.prune_factor * rj, cfg.vox(cfg.prune_min_length)))
        ci = np.nonzero(cand)[0]
        if len(ci):  # keep twigs that reach an opening
            op = _opening_type(coords[cur][tip[ci]], mouth_vox, mouth_side)
            ci = ci[op == 0]
        if len(ci) == 0:
            break
        doomed = np.zeros(len(indptr) - 1, bool)
        doomed[ci] = True
        pid = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
        kill = doomed[pid] & (deg[idx] <= 2)                 # the junction voxel stays
        alive[cur[idx[kill]]] = False
        n_pruned_total += len(ci)
    info["n_pruned_twigs"] = int(n_pruned_total)
    info["skeleton_voxels"] = int(alive.sum())

    # ------------------------------------------------------------ branch geometry
    idx, indptr = _path_arrays(sk)
    C = np.asarray(sk.coordinates, float)
    node_r = np.maximum(values[cur] - bias, 0.5)             # radius at every skeleton voxel
    deg = np.asarray(sk.degrees)
    npaths = len(indptr) - 1
    P_raw = C[idx]
    P, pid, a, b = _smooth_paths(P_raw, indptr)
    g = np.arange(len(P))
    nxt = np.minimum(g + 1, b)
    prv = np.maximum(g - 1, a)
    seg_next = np.linalg.norm(P[nxt] - P, axis=1)
    seg_prev = np.linalg.norm(P - P[prv], axis=1)
    dl = 0.5 * (seg_next + seg_prev)                       # length owned by each point
    w = int(max(1, round(cfg.vox(cfg.tangent_window))))
    tang = P[np.minimum(g + w, b)] - P[np.maximum(g - w, a)]
    r = node_r[idx]                                        # radius along the paths (voxels)
    off = np.array([s.start for s in roi.bbox], float)
    phi, theta, s_norm, ang, rad_dist = frame.angles(P_raw + off, tang)
    dp, de = depth_at(P_raw)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where(np.isfinite(de), de / (de + dp + 1e-9), np.nan)
        radial = rad_dist / (rad_dist + dp + 1e-9)         # 0 on the bone axis, 1 at the outer surface

    red = lambda v, fn=np.add: _reduce(v, indptr, fn)
    L = red(dl)
    # calibre statistics ignore the parts of a branch lying inside a junction
    # (within one junction radius of a branching node), where the inscribed
    # sphere belongs to the parent pore
    first, last = idx[indptr[:-1]], idx[indptr[1:] - 1]
    arc = np.cumsum(seg_prev)
    arc -= arc[a]
    z0 = np.where(deg[first] > 2, node_r[first], 0.0)[pid]
    z1 = (L - np.where(deg[last] > 2, node_r[last], 0.0))[pid]
    core = (arc >= z0) & (arc <= z1)
    ncore = red(core.astype(float))
    core |= (ncore < 3)[pid]                                 # too short: use the whole branch
    dlc = np.where(core, dl, 0.0)
    Lc = np.maximum(red(dlc), 1e-9)
    L_vox = np.asarray(sk.path_lengths())
    chord = np.linalg.norm(C[first] - C[last], axis=1)
    rmean = red(r * dlc) / Lc
    r2 = red(r ** 2 * dlc) / Lc
    # length-weighted orientation tensor per branch -> principal direction
    tn = tang / (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12)
    T = np.stack([red(tn[:, i] * tn[:, j] * dl) for i in range(3) for j in range(3)], 1).reshape(npaths, 3, 3)
    _, ev = np.linalg.eigh(T + np.eye(3) * 1e-12)
    bdir = ev[:, :, 2]
    Ls = np.maximum(L, 1e-9)
    mid = np.stack([red(P_raw[:, k] * dl) / Ls for k in range(3)], 1)
    bphi, btheta, bs, bang, _ = frame.angles(mid + off, bdir)
    d0, d1 = deg[first], deg[last]
    btype = np.where(first == last, 3, np.where((d0 == 1) & (d1 == 1), 0, np.where((d0 == 1) | (d1 == 1), 1, 2)))
    cls_pt = classify(phi, theta, cfg.longitudinal_max_angle, cfg.transverse_min_angle)

    def frac(name):
        return red(np.where(cls_pt == name, dl, 0.0)) / Ls

    with np.errstate(invalid="ignore", divide="ignore"):
        tort = np.where((btype != 3) & (chord > 0), np.maximum(L / chord, 1.0), np.nan)
    has_rel = bool(np.isfinite(rel).any())
    br = pd.DataFrame({
        "bone": roi.name, "branch": np.arange(npaths),
        "node_src": first, "node_dst": last,
        "type": pd.Categorical([BRANCH_TYPES[t] for t in btype], categories=list(BRANCH_TYPES.values())),
        "length": L * vs, "length_voxelpath": L_vox * vs, "chord": chord * vs, "tortuosity": tort,
        "radius": rmean * vs, "diameter": 2 * rmean * vs,
        "radius_min": red(np.where(core, r, np.inf), np.minimum) * vs,
        "radius_max": red(np.where(core, r, 0.0), np.maximum) * vs,
        "radius_cv": np.sqrt(np.maximum(r2 - rmean ** 2, 0)) / np.maximum(rmean, 1e-9),
        "volume": np.pi * red(r ** 2 * dl) * vs ** 3, "surface": 2 * np.pi * red(r * dl) * vs ** 2,
        "resistance_geom": red(dl / r ** 4) / vs ** 3,       # integral dl / r^4
        "phi": bphi, "theta": btheta,
        "orientation": classify(bphi, btheta, cfg.longitudinal_max_angle, cfg.transverse_min_angle),
        "frac_longitudinal": frac("longitudinal"), "frac_radial": frac("radial"),
        "frac_circumferential": frac("circumferential"), "frac_oblique": frac("oblique"),
        "dir_z": bdir[:, 0], "dir_y": bdir[:, 1], "dir_x": bdir[:, 2],
        "z": (mid[:, 0] + off[0]) * vs, "y": (mid[:, 1] + off[1]) * vs, "x": (mid[:, 2] + off[2]) * vs,
        "axial_pos": bs, "sector_angle": bang,
        "radial_pos": red(radial * dl) / Ls,
        "rel_depth": (red(np.nan_to_num(rel) * dl) / Ls) if has_rel else np.nan,
        "dist_periosteal": red(dp * dl) / Ls * vs,
        "dist_endosteal": (red(np.where(np.isfinite(de), de, 0) * dl) / Ls * vs) if has_rel else np.nan,
    })
    br["aspect_ratio"] = br.length / br.diameter

    # ----------------------------------------------- merge junction clusters (graph level)
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    short = (btype == 2) & (L < cfg.merge_junction_factor * 0.5 * (node_r[first] + node_r[last]))
    for s_, d_ in zip(first[short], last[short]):
        ra, rb = find(int(s_)), find(int(d_))
        if ra != rb:
            parent[rb] = ra
    info["n_merged_junction_links"] = int(short.sum())
    br = br.loc[~short].reset_index(drop=True)
    if parent:
        br["node_src"] = [find(int(v)) for v in br.node_src]
        br["node_dst"] = [find(int(v)) for v in br.node_dst]
    br["branch"] = np.arange(len(br))

    # ------------------------------------------------------------------ node table
    nodes, cnt = np.unique(np.concatenate([br.node_src.values, br.node_dst.values]), return_counts=True)
    nd = pd.DataFrame({"bone": roi.name, "node": nodes, "degree": cnt,
                       "z": (C[nodes, 0] + off[0]) * vs, "y": (C[nodes, 1] + off[1]) * vs,
                       "x": (C[nodes, 2] + off[2]) * vs, "radius": node_r[nodes] * vs})
    kind = np.where(cnt >= 3, "junction", np.where(cnt == 2, "pass", "end_blind")).astype(object)
    ends = np.nonzero(cnt == 1)[0]
    if len(ends):
        op = _opening_type(C[nodes[ends]], mouth_vox, mouth_side)
        kind[ends[op == 1]] = "end_periosteal"
        kind[ends[op == 2]] = "end_endosteal"
    nd["kind"] = kind
    kser = pd.Series(kind, index=nodes)
    rser = pd.Series(node_r[nodes] * vs, index=nodes)
    br["length_skeleton"] = br.length
    if cfg.tip_extension:   # thinning retracts free tips by about one local radius
        ext = np.zeros(len(br))
        for col in ("node_src", "node_dst"):
            is_tip = (kser.reindex(br[col]).values == "end_blind") & (br.node_src != br.node_dst).values
            ext += np.where(is_tip, rser.reindex(br[col]).values, 0.0)
        br["length"] = br.length + ext
        br["chord"] = br.chord + ext
        br["aspect_ratio"] = br.length / br.diameter
    br["src_kind"] = kser.reindex(br.node_src).values
    br["dst_kind"] = kser.reindex(br.node_dst).values
    # recompute topological type after merging
    ksrc = pd.Series(br.src_kind).str.startswith("end").values
    kdst = pd.Series(br.dst_kind).str.startswith("end").values
    t = np.where(br.node_src == br.node_dst, "cycle", np.where(ksrc & kdst, "isolated",
                                                               np.where(ksrc | kdst, "terminal", "link")))
    br["type"] = pd.Categorical(t, categories=list(BRANCH_TYPES.values()))
    points = {"coords": ((P_raw + off) * vs).astype(np.float32), "path": pid.astype(np.int32),
              "radius": (r * vs).astype(np.float32), "dl": (dl * vs).astype(np.float32),
              "phi": phi.astype(np.float32), "theta": theta.astype(np.float32), "cls": cls_pt,
              "rel_depth": rel.astype(np.float32), "radial_pos": radial.astype(np.float32),
              "axial_pos": s_norm.astype(np.float32), "sector_angle": ang.astype(np.float32),
              "tangent": tn.astype(np.float32), "indptr": indptr, "kept": ~short}
    return sk, br, nd, points, info
