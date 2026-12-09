"""Bone identification, tissue envelope and pore-space compartments.

A binary bone mask does not distinguish the pores *inside* a bone from the
background *outside* it.  This module recovers that information:

1. ``find_bones``       - label the individual bones on a coarse grid (touching
                          bones are separated: seeds = eroded cortical shells,
                          assignment by geodesic distance inside the bone)
2. ``init_labels``      - full-resolution label volume of one bone's bounding box
3. ``tissue_envelope``  - "shrink-wrap": EDT-based closing + virtual lids on
                          truncated ends + 3D hole filling -> internal void
4. ``classify_pores``   - internal void ->
                            pore network (the tunnel system that is analysed)
                            macro void   (optional: cavities wider than a threshold)
                            closed pores (small pores without connection)
                            excluded     (surface films / roughness / noise)

Memory: the state of a bone is one ``uint8`` label volume plus sparse arrays
(values stored only at pore voxels).  Float volumes and 32-bit label volumes
exist only transiently, one at a time.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cc3d
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .backend import Backend, _shift_max, _OFF
from .io import binarize

log = logging.getLogger("bonecanalnet")

EXTERIOR, BONE, MACRO, CANAL, LACUNA, EXCLUDED, OTHER, VOID = 0, 1, 2, 3, 4, 5, 6, 7
PORE, CLOSED = CANAL, LACUNA          # neutral names for the same codes
CLASS_NAMES = {EXTERIOR: "exterior", BONE: "bone", MACRO: "macro void (cavity)", CANAL: "pore network",
               LACUNA: "closed pores", EXCLUDED: "excluded void (films/roughness/noise)", OTHER: "other bone"}
_NB26 = _OFF[1] + _OFF[2] + _OFF[3]


@dataclass
class BoneROI:
    index: int
    name: str
    bbox: tuple                 # tuple of slices in the full volume (padded)
    coarse_voxels: int
    faces: list = field(default_factory=list)   # (axis, side) volume faces touched by the bbox
    parts: int = 1              # separate pieces that form this bone (2 = epiphysis detached at the growth plate)


class SparseMap:
    """Values defined on a subset of voxels: sorted flat indices + values."""

    def __init__(self, idx, val, shape):
        self.idx, self.val, self.shape = idx, val, tuple(shape)

    def at(self, coords, default=0.0):
        """Look up integer voxel coordinates (n,3)."""
        c = np.asarray(coords).astype(np.int64)
        flat = (c[:, 0] * self.shape[1] + c[:, 1]) * self.shape[2] + c[:, 2]
        pos = np.searchsorted(self.idx, flat)
        pos[pos >= len(self.idx)] = max(len(self.idx) - 1, 0)
        ok = (self.idx[pos] == flat) if len(self.idx) else np.zeros(len(flat), bool)
        out = np.full(len(flat), default, np.float32)
        out[ok] = self.val[pos[ok]]
        return out

    def dense(self, dtype=np.float32):
        out = np.zeros(self.shape, dtype)
        out.reshape(-1)[self.idx] = self.val
        return out


def flat_index(mask):
    idx = np.flatnonzero(mask)
    return idx.astype(np.uint32) if mask.size < 2 ** 32 else idx


def largest_component(mask, be, connectivity=26):
    lab, n = be.label(mask, connectivity)
    if n == 0:
        be.release(lab)
        return np.zeros(mask.shape, bool)
    counts = cc3d.statistics(lab)["voxel_counts"]
    out = lab == (int(np.argmax(counts[1:])) + 1)
    be.release(lab)
    return out


def remove_small(mask, min_voxels, be, connectivity=26):
    """Drop connected components with fewer than ``min_voxels`` voxels."""
    lab, n = be.label(mask, connectivity)
    if n == 0:
        be.release(lab)
        return mask.copy()
    keep = cc3d.statistics(lab)["voxel_counts"] >= min_voxels
    keep[0] = False
    out = keep[lab]
    be.release(lab)
    return out


# --------------------------------------------------------------------------- bones
def _coarse_fraction(vol, c, bone_value, slab=64):
    """Block-mean down-sampling of the bone mask, computed slab-wise."""
    Z, Y, X = vol.shape
    zc, yc, xc = Z // c, Y // c, X // c
    out = np.empty((zc, yc, xc), np.float32)
    step = max(slab // c, 1)
    for i in range(0, zc, step):
        j = min(i + step, zc)
        b = binarize(np.asarray(vol[i * c:j * c, :yc * c, :xc * c]), bone_value)
        out[i:j] = b.reshape(j - i, c, yc, c, xc, c).mean(axis=(1, 3, 5), dtype=np.float32)
    return out


def _large(counts, frac):
    order = np.argsort(counts)[::-1]
    if len(order) == 0:
        return []
    return [int(o) + 1 for o in order if counts[o] >= frac * counts[order[0]]]


def _seal_faces(closed):
    """Virtual lids: fill the 2D holes of the mask on every array face it touches."""
    lids = []
    for ax in range(3):
        for side in (0, 1):
            sl = [slice(None)] * 3
            sl[ax] = 0 if side == 0 else closed.shape[ax] - 1
            face = closed[tuple(sl)]
            if face.any():
                closed[tuple(sl)] = ndi.binary_fill_holes(face)
                lids.append((ax, side))
    return lids


def _fine_erosion_seeds(vol, labels, comp_label, c, cfg, be, n_wanted, extra_frac=None, main_frac=None):
    """Seeds for separating bones that are one piece on the coarse grid, found
    at full resolution.

    1. The pieces as they are.  The coarse grid closes narrow joint spaces, so
       the bones are often separate at full resolution.
    2. If the largest piece still holds several bones: fused bones typically
       touch through a bridge only a few voxels thick, while the shell of each
       bone is thicker.  A small erosion removes the bridge (and the thin
       trabeculae) but leaves every bone as one large connected piece.  The
       erosion radius is increased until at least ``n_wanted`` main pieces
       appear.

    A *main piece* has at least ``main_frac`` of the size of the largest
    piece.  For a knee this is 15 %, the same limit that tells whether femur
    and tibia are fused: a fibula (about 6 % of the fused femur and tibia in a
    real scan) must not be taken for the second main bone.  With
    ``extra_frac`` the smaller pieces that are separate at full resolution
    (fibula, patella ...) are returned as seeds of their own, after the main
    ones.  Returns a list of (coarse seed mask, size) and the radius used."""
    bb = cc3d.statistics((labels == comp_label).astype(np.uint8))["bounding_boxes"][1]
    sl = tuple(slice(int(s_.start * c), int(min(s_.stop * c, vol.shape[ax]))) for ax, s_ in enumerate(bb))
    blk = binarize(np.asarray(vol[sl]), cfg.bone_value)
    blk &= upsample_labels((labels == comp_label).view(np.uint8), c, sl, blk.shape).view(bool)
    shp = tuple(-(-n // c) for n in blk.shape)
    main_frac = float(main_frac or max(cfg.min_bone_fraction, 0.05))
    z0, y0, x0 = (s_.start // c for s_ in sl)

    def coarse(m):
        m = np.pad(m, [(0, t * c - n_) for t, n_ in zip(shp, m.shape)])
        mc = m.reshape(shp[0], c, shp[1], c, shp[2], c).any(axis=(1, 3, 5))
        full = np.zeros(labels.shape, bool)
        tz, ty, tx = (min(n_, f_ - o) for n_, f_, o in zip(shp, labels.shape, (z0, y0, x0)))
        full[z0:z0 + tz, y0:y0 + ty, x0:x0 + tx] = mc[:tz, :ty, :tx]
        return full

    # ---- 1. the pieces as they are
    lab, n = be.label(blk, 26)
    counts = cc3d.statistics(lab)["voxel_counts"][1:]
    large = _large(counts, main_frac)
    order = _large(counts, extra_frac) if extra_frac else list(large)
    if len(large) >= n_wanted:
        keep = large[:n_wanted] + [k for k in order if k not in large[:n_wanted]][:8]
        out = [(coarse(lab == k), int(counts[k - 1])) for k in (keep if extra_frac else large[:n_wanted])]
        be.release(lab)
        return out, 0.0
    # ---- 2. the largest piece holds several bones: erode it
    extras = [(coarse(lab == k), int(counts[k - 1])) for k in order[1:9]] if extra_frac else []
    target = (lab == order[0]) if (extra_frac and len(order)) else blk
    be.release(lab)
    del lab
    for r in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        er = be.erode(target, r)
        if not er.any():
            break
        lab, n = be.label(er, 26)
        del er
        counts = cc3d.statistics(lab)["voxel_counts"][1:]
        large = _large(counts, main_frac)
        if len(large) >= n_wanted:
            out = [(coarse(lab == k), int(counts[k - 1])) for k in large[:n_wanted]] + extras
            be.release(lab)
            return out, r
        be.release(lab)
    return [], None


def _split_fused(vol, labels, big, n_target, c, cfg, be, extra_frac=None, main_frac=None):
    """Separate bones that are one piece on the coarse grid.  Seeds are the
    pieces found at full resolution - as they are if they are separate there,
    otherwise after a small erosion - and every bone cell of the fused
    component goes to its nearest seed.  ``extra_frac``: also keep smaller
    pieces (relative size) that are separate at full resolution."""
    deficit = n_target - len(big)
    new = labels.astype(np.uint32).copy()
    next_label = int(new.max()) + 1
    done = []
    for comp_label in big:
        if deficit <= 0:
            break
        seeds, r = _fine_erosion_seeds(vol, labels, comp_label, c, cfg, be, 2, extra_frac, main_frac)
        k = len(seeds) if extra_frac else min(len(seeds), deficit + 1)
        if k < 2:
            continue
        sid = np.zeros(labels.shape, np.uint8)
        for i, (m, _) in enumerate(seeds[:k], start=1):
            sid[m & (sid == 0)] = i
        idx = ndi.distance_transform_edt(sid == 0, return_distances=False, return_indices=True)
        owner = sid[tuple(idx)]
        del idx
        cells = labels == comp_label
        for i in range(2, k + 1):                      # seed 1 keeps the original label
            new[cells & (owner == i)] = next_label
            next_label += 1
        deficit -= min(k - 1, deficit)
        done.append({"component": int(comp_label), "erosion_vox": r, "seed_voxels": [v for _, v in seeds[:k]]})
    return (new, done) if deficit <= 0 else (None, done)


KNEE_ORDER = ["femur", "tibia", "fibula", "patella"]
KNEE_MAIN_FRACTION = 0.15      # femur and tibia: the second-largest piece has at least this share of the largest


def _points(labels, lab_id, c, max_pts=15000):
    """Full-resolution coordinates of (a sample of) the cells of one coarse component."""
    p = np.argwhere(labels == lab_id)
    if len(p) > max_pts:
        p = p[:: int(np.ceil(len(p) / max_pts))]
    return (p.astype(np.float64) + 0.5) * c


def _elongation(pts):
    if len(pts) < 10:
        return 1.0
    w = np.linalg.eigvalsh(np.cov((pts - pts.mean(0)).T))
    return float(np.sqrt(w[2] / max(w[1], 1e-9)))


FLEXION_MIN = 25.0          # degrees: below this the bend of the knee does not tell front from back


def _axis_to(P, towards):
    """Centroid and long axis (unit vector pointing to ``towards``) of a point cloud."""
    cen = P.mean(0)
    e = np.linalg.eigh(np.cov((P - cen).T))[1][:, 2]
    return cen, (e if (np.asarray(towards, float) - cen) @ e > 0 else -e)


def _perp(v, e):
    v = np.asarray(v, float)
    v = v - (v @ e) * e
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


def _attached_fibula(body, min_len=0.25, min_elong=3.0, max_area=0.35):
    """A thin bone that runs alongside a main bone and is fused to it (the
    fibula of rodents joins the tibia): in the sections across the long array
    axis it is a second, much smaller outline over a long stretch.  Returns
    the mask of its cells (where it is separate in the sections) or None."""
    ax = _long_array_axis(body)
    B = np.moveaxis(body, ax, 0)
    C = np.zeros(B.shape, bool)
    n_sl = 0
    st2 = np.ones((3, 3), bool)
    for i in range(B.shape[0]):
        sec = B[i]
        if not sec.any():
            continue
        n_sl += 1
        lab, n = ndi.label(ndi.binary_fill_holes(sec), structure=st2)
        if n < 2:
            continue
        area = np.bincount(lab.ravel())[1:]
        big = int(area.argmax())
        small = [k + 1 for k in range(n) if k != big and 6 <= area[k] <= max_area * area[big]]
        if small:
            C[i] = np.isin(lab, small) & sec
    if n_sl < 8 or not C.any():
        return None
    lab3, n3 = cc3d.connected_components(C, connectivity=26, return_N=True)
    st = cc3d.statistics(lab3)
    best = None
    for k in range(1, n3 + 1):
        bb = st["bounding_boxes"][k]
        length = (bb[0].stop - bb[0].start) / n_sl
        if length < min_len or _elongation(np.argwhere(lab3[bb] == k).astype(float)) < min_elong:
            continue
        if best is None or length > best[0]:
            best = (length, k)
    return None if best is None else np.moveaxis(lab3 == best[1], 0, ax)


def _name_knee(pts: dict, counts: dict, fibula_of=None, femur_towards="auto"):
    """Names for the pieces of a knee scan.  ``pts``: piece id -> points,
    ``counts``: id -> size.  The two largest pieces are femur and tibia.

    * The **fibula** is the long thin bone: a piece of its own, or attached to
      a main bone (``fibula_of`` = (main id, fibula id)).  The bone it runs
      along is the tibia.
    * The **patella** is the largest compact piece, accepted only if it is
      clearly larger than the other small bones (fabellae, ossified menisci,
      fragments) and lies on the outer side of the bent knee.  The bone next
      to it is the femur.
    * ``femur_towards`` ("+z", "-y", ...): the mounting of the scans, if it is
      the same for all - overrules the landmarks.
    Returns names, notes, how the names were found, and details."""
    from scipy.spatial import cKDTree
    order = sorted(counts, key=counts.get, reverse=True)
    names, notes = {}, []
    if len(order) < 2:
        return ({order[0]: "bone_1"} if order else {}), ["only one bone component found in a knee scan"], "unverified", {}
    a, b = order[:2]
    rest = order[2:]
    el = {i: _elongation(pts[i]) for i in rest}
    ca, ea = _axis_to(pts[a], pts[b].mean(0))
    cb, eb = _axis_to(pts[b], pts[a].mean(0))
    flexion = float(np.degrees(np.arccos(np.clip(ea @ -eb, -1, 1))))          # 0 = straight knee
    det = {"flexion_deg": round(flexion, 1), "fibula": None, "patella": None}
    ta, tb = cKDTree(pts[a]), cKDTree(pts[b])
    votes = []
    # ---- fibula
    fib = None
    if fibula_of is not None:
        fib = fibula_of[1]
        votes.append(("fibula", fibula_of[0]))
        det["fibula"] = "attached to the tibia"
    else:
        fib = max((i for i in rest if el[i] >= 3.0), key=lambda i: counts[i], default=None)
        if fib is not None:
            da, db = ta.query(pts[fib])[0].min(), tb.query(pts[fib])[0].min()
            votes.append(("fibula", a if da < db else b))        # the bone next to the fibula is the tibia
            det["fibula"] = "separate piece"
    # ---- patella
    compact = sorted((i for i in rest if i != fib and el[i] < 3.0), key=lambda i: counts[i], reverse=True)
    pat = None
    if compact:
        c0 = compact[0]
        dominant = len(compact) == 1 or counts[c0] >= 2.0 * counts[compact[1]]
        if dominant and counts[c0] >= 0.02 * min(counts[a], counts[b]):
            da, db = ta.query(pts[c0])[0].min(), tb.query(pts[c0])[0].min()
            m, cm, em, co = (a, ca, ea, cb) if da < db else (b, cb, eb, ca)      # the main bone it sits on
            front = _perp(pts[c0].mean(0) - cm, em)
            back = _perp(co - cm, em)                                           # a bent knee: the other bone lies behind
            if flexion >= FLEXION_MIN and front is not None and back is not None and front @ back > 0.5:
                notes.append("a compact bone like a patella lies on the inner side of the bent knee - not used as patella")
            else:
                pat = c0
                votes.append(("patella", b if m == a else a))    # the bone next to the patella is the femur -> the other is the tibia
                det["patella"] = "found"
        else:
            det["patella"] = "not found (no small bone stands out by its size)"
    # ---- decision
    tib, status = None, "unverified"
    if votes:
        tib = votes[0][1]
        status = "by landmarks (" + " and ".join(v[0] for v in votes) + ")"
        if len(votes) == 2 and votes[0][1] != votes[1][1]:
            notes.append("fibula and patella disagree about which bone is the tibia - the fibula was followed; check the bone names")
            status = "landmarks disagree"
    ft = str(femur_towards or "auto").strip().lower()
    if ft != "auto":
        try:
            sign = {"+": 1.0, "-": -1.0}[ft[0]]
            ax = "zyx".index(ft[1])
        except (KeyError, ValueError, IndexError):
            raise ValueError(f"femur_towards: '{femur_towards}' - use auto or one of +z -z +y -y +x -x (z = slice number, y = rows, x = columns)")
        fem_p = a if sign * (ca[ax] - cb[ax]) > 0 else b
        tib_p = b if fem_p == a else a
        if tib is not None and tib != tib_p:
            notes.append(f"the landmarks ({status}) contradict `femur_towards: {femur_towards}` - the setting was followed; "
                         "check the bone names of this specimen (was it mounted the other way round?)")
        tib, status = tib_p, f"by the mounting of the scan (femur_towards: {femur_towards})" + \
            ("" if not votes else ", " + ("confirmed" if not notes or "contradict" not in notes[-1] else "contradicted") + " by the landmarks")
    if tib is None:
        tib = b
        notes.append("neither fibula nor patella was found: femur/tibia were named by size (larger = femur) - check the bone "
                     "names; if all scans are mounted alike, set `femur_towards`")
    fem = b if tib == a else a
    names[fem], names[tib] = "femur", "tibia"
    if fib is not None:
        names[fib] = "fibula"
    if pat is not None:
        names[pat] = "patella"
    return names, notes, status, det


def _merge_epiphyses(pts: dict, counts: dict):
    """Epiphyses that the growth plate separates from their bone.

    In young animals, and in rodents at any age, the growth plate is not
    mineralised: in CT the epiphysis is a piece of its own.  For each of the
    two main pieces, a further piece is its epiphysis if it caps the joint-side
    end: it lies on the long axis of the main piece (not beside it, like the
    patella), just beyond its end, within a growth-plate width of it, and is
    not small.  Returns ``{main id: epiphysis id}``."""
    from scipy.spatial import cKDTree
    order = sorted(counts, key=counts.get, reverse=True)
    if len(order) < 3:
        return {}
    a, b = order[:2]
    cand = {}
    for m, o in ((a, b), (b, a)):
        P = pts[m]
        cen = P.mean(0)
        e1 = np.linalg.eigh(np.cov((P - cen).T))[1][:, 2]
        if (pts[o].mean(0) - cen) @ e1 < 0:
            e1 = -e1                                  # e1 points to the joint
        s = (P - cen) @ e1
        s_end = np.percentile(s, 99.5)
        length = s_end - np.percentile(s, 0.5)
        near = s > s_end - 0.15 * length
        R = np.percentile(np.linalg.norm((P[near] - cen) - np.outer(s[near], e1), axis=1), 90)     # radius of the bone at its end
        tree = cKDTree(P)
        for f in order[2:]:
            if counts[f] < 0.02 * counts[m]:
                continue
            fc = pts[f].mean(0)
            sf = (fc - cen) @ e1
            rho = np.linalg.norm((fc - cen) - sf * e1)
            dmin = float(tree.query(pts[f])[0].min())
            if rho < 0.75 * R and dmin < 0.6 * R and s_end - 0.25 * R < sf < s_end + 2.0 * R:
                if f not in cand or dmin < cand[f][1]:
                    cand[f] = (m, dmin)
    out = {}
    for f, (m, _) in sorted(cand.items(), key=lambda kv: -counts[kv[0]]):
        out.setdefault(m, f)                           # the largest candidate of each main piece
    return out


def _anatomy(pts: dict, names: dict, analysed: list, knee: bool, flexion=None):
    """Landmarks that orient each analysed bone: the nearest point of a
    neighbouring bone (which end faces the joint) and references for the
    angular position around the bone.

    Knee: *anterior* is the side of the patella; without a patella it is the
    outer side of the bent knee (opposite to the neighbouring bone), if the
    knee is bent by at least ``FLEXION_MIN`` degrees.  *Lateral* is the side
    of the head of the fibula; whether that is the left or the right of the
    frame is decided once for the specimen, from all analysed bones together,
    and returned as ``lateral_sign``."""
    from scipy.spatial import cKDTree
    inv = {v: k for k, v in names.items()}
    out = {}
    for i in analysed:
        others = [j for j in analysed if j != i] or [j for j in pts if j != i]
        rec = {"joint_ref": None, "anterior_ref": None, "lateral_ref": None, "relative_ref": None,
               "anterior_source": None, "lateral_sign": None}
        if others:
            tree = cKDTree(pts[i])
            best = None
            for j in others:
                d, _ = tree.query(pts[j])
                k = int(np.argmin(d))
                if best is None or d[k] < best[0]:
                    best = (float(d[k]), pts[j][k])
            rec["joint_ref"] = best[1].tolist()
            rec["relative_ref"] = np.concatenate([pts[j] for j in others]).mean(0).tolist()
        if knee:
            cen = pts[i].mean(0)
            if "patella" in inv and inv["patella"] != i:
                rec["anterior_ref"], rec["anterior_source"] = pts[inv["patella"]].mean(0).tolist(), "patella"
            elif flexion is not None and flexion >= FLEXION_MIN and rec["relative_ref"] is not None:
                # mirror image of the neighbouring bone: points to the outer (anterior) side of the bent knee
                rec["anterior_ref"], rec["anterior_source"] = (2 * cen - np.asarray(rec["relative_ref"])).tolist(), "flexion"
            if "fibula" in inv and inv["fibula"] != i and rec["joint_ref"] is not None:
                F = pts[inv["fibula"]]
                d = np.linalg.norm(F - np.asarray(rec["joint_ref"]), axis=1)
                rec["lateral_ref"] = F[d <= np.percentile(d, 20)].mean(0).tolist()       # the head of the fibula
        out[names[i]] = rec
    side = None
    if knee:
        h, n = 0.0, 0
        sign_of = {}
        for i in analysed:
            rec = out[names[i]]
            if rec["anterior_ref"] is None or rec["lateral_ref"] is None or rec["joint_ref"] is None:
                continue
            cen, e = _axis_to(pts[i], rec["joint_ref"])
            ant, lat = _perp(np.asarray(rec["anterior_ref"]) - cen, e), _perp(np.asarray(rec["lateral_ref"]) - cen, e)
            if ant is None or lat is None:
                continue
            g = 1.0 if names[i] == "femur" else -1.0          # the shaft of the tibia points the other way
            sign_of[i] = g
            h += g * float(lat @ np.cross(-e, ant))
            n += 1
        if n and abs(h / n) >= 0.15:
            for i, g in sign_of.items():
                out[names[i]]["lateral_sign"] = int(np.sign(h) * g)
            # knees of the same side of the body have the same value; which value is "left" depends on how the
            # scanner stores the image stack (a mirrored stack swaps them)
            side = {"handedness": int(np.sign(h)), "confidence": round(abs(h / n), 2)}
    return out, side


def find_bones(vol, cfg, be: Backend, aux=None):
    """Locate the bones.  Returns ``(rois, nearest, c, info)``; ``nearest`` is a
    coarse map with the index of the bone every coarse cell belongs to.

    ``cfg.n_bones`` may be an integer or ``"auto"`` (= number of large,
    separate bone components).  ``aux``: coarse maps from the CT segmentation
    (``ctseg.segment``), used to reject objects that are not bone."""
    n_vox = float(np.prod(vol.shape))
    c = cfg.label_coarse_factor
    if c == "auto":
        c = 1 if n_vox < 3e7 else (2 if n_vox < 2.5e8 else 4)
    c = int(c)
    frac = _coarse_fraction(vol, c, cfg.bone_value)
    anyb = frac > 0                      # keeps thin trabeculae connected
    half = frac >= 0.5                   # keeps narrow gaps between bones open
    del frac
    labels, n = cc3d.connected_components(anyb, connectivity=26, return_N=True)
    counts = cc3d.statistics(labels)["voxel_counts"][1:]
    knee = str(getattr(cfg, "anatomy", "generic")).lower() == "knee"
    min_frac = min(cfg.min_bone_fraction, 0.003) if knee else cfg.min_bone_fraction     # knee: keep fibula / patella as landmarks
    big = _large(counts, min_frac)
    info = {"coarse_factor": c, "components_found": int(n), "n_bones_requested": cfg.n_bones, "split_applied": False,
            "excluded_objects": []}
    # ---- objects that are not bone (sample holder, tube): their densest parts stay far below the bone peak
    seg = (aux or {}).get("info")
    if aux is not None and aux.get("grey") is not None and seg and getattr(cfg, "exclude_low_density_objects", True):
        g, kg = aux["grey"], aux["stride"]
        sgn = 1.0 if seg["bone_is_bright"] else -1.0
        limit = sgn * seg["threshold"] + 0.5 * (sgn * seg["mode_bone"] - sgn * seg["threshold"])
        for l in list(big):
            p = (np.argwhere(labels == l)[::7] * c) // kg
            p = np.minimum(p, np.array(g.shape) - 1)
            p90 = float(np.percentile(g[p[:, 0], p[:, 1], p[:, 2]], 90))
            if p90 < limit:
                nvox = float(counts[l - 1]) * c ** 3
                big.remove(l)
                labels[labels == l] = 0
                counts[l - 1] = 0
                info["excluded_objects"].append({"voxels": nvox, "density_p90": p90 * sgn})
                log.warning("an object of %.2e voxels is less dense than bone (90th percentile %.4g, bone peak %.4g) - "
                            "treated as sample holder and excluded", nvox, p90 * sgn, seg["mode_bone"])
        anyb &= labels > 0
        half &= labels > 0
        big = _large(counts, min_frac)
    auto = isinstance(cfg.n_bones, str)
    n_target = len(big) if auto else int(cfg.n_bones)
    if knee:
        # femur and tibia must be two components of comparable size; if the second largest is tiny they are fused
        fused = len(big) < 2 or counts[big[1] - 1] < KNEE_MAIN_FRACTION * counts[big[0] - 1]
        n_target = len(big) + 1 if fused else len(big)
        if fused:
            log.info("knee scan: femur and tibia are one piece on the coarse grid - looking for the pieces at full resolution")
    info["large_components"] = len(big)
    if len(big) < n_target and cfg.split_touching:
        new, done = _split_fused(vol, labels, big, n_target, c, cfg, be, extra_frac=min_frac if knee else None,
                                 main_frac=KNEE_MAIN_FRACTION if knee else None)
        if new is not None:
            labels = new
            eroded = [d for d in done if d["erosion_vox"]]
            info.update(split_applied=True, split_method="fine erosion" if eroded else "pieces at full resolution", split_details=done)
            if eroded:
                log.warning("bones touch each other in the segmentation - separated at their thin contact "
                            "(erosion %s vox); check the bone labels on the QC figure",
                            ", ".join(str(d["erosion_vox"]) for d in eroded))
            else:
                log.info("the bones are separate at full resolution (%d pieces; they only touch on the coarse grid)",
                         sum(len(d["seed_voxels"]) for d in done))
        else:
            # Fallback (broad contact): seeds are the cores that survive a
            # progressive erosion on the coarse grid; every bone cell is then
            # given to the seed that is closest *through bone*.
            from skimage.segmentation import watershed
            dt = be.edt(half)
            for r in np.arange(1.0, max(float(dt.max()), 1.5), 0.5):
                seeds, ns = cc3d.connected_components(dt > r, connectivity=26, return_N=True)
                if ns < n_target:
                    continue
                sc = cc3d.statistics(seeds)["voxel_counts"][1:]
                sbig = _large(sc, max(cfg.min_bone_fraction, 0.05))
                if len(sbig) >= n_target:
                    markers = np.zeros(seeds.shape, np.int32)
                    for i, s_ in enumerate(sbig[:n_target], start=1):
                        markers[seeds == s_] = i
                    labels = watershed(np.zeros(anyb.shape, np.uint8), markers, mask=anyb).astype(np.uint32)
                    info.update(split_applied=True, split_method="erosion", split_erosion_vox=float(r * c))
                    log.warning("bones touch each other - separated by erosion seeds (%.0f vox); "
                                "check the bone labels on the QC figure", r * c)
                    break
            del dt
        if info["split_applied"]:
            counts = np.bincount(labels.ravel())[1:]
            big = [int(o) + 1 for o in np.argsort(counts)[::-1] if counts[o] > 0]
            big = [l for l in big if counts[l - 1] >= min_frac * counts[big[0] - 1]]
    if len(big) < n_target:
        log.warning("only %d bone component(s) found (expected %d)", len(big), n_target)
    if auto:
        log.info("n_bones: auto -> %d bone(s) found", len(big))
    if not knee:
        big = big[:n_target]
    elif len(big) < 2 or counts[big[1] - 1] < KNEE_MAIN_FRACTION * counts[big[0] - 1]:
        # never analyse a fibula or a patella under the name of a main bone
        raise RuntimeError("knee scan: femur and tibia could not be separated - they are one piece of bone even after erosion "
                           "(fused joint, or only one of the two bones in the scan). This specimen cannot be analysed bone by bone. "
                           "Check the figure of the bone mask; if the bones touch over a wide area, a higher threshold or a manual "
                           "separation of the mask is needed.")
    names_by_id, naming = {}, "by " + str(cfg.bone_order)
    others = []                                # labelled pieces that are not analysed (kept apart from the analysed bones)
    if knee and big:
        labels = labels.astype(np.uint32)
        cnt = np.bincount(labels.ravel(), minlength=int(labels.max()) + 1)
        # ---- a fibula fused to its tibia becomes a piece of its own
        fibula_of = None
        if getattr(cfg, "detach_fibula", True) and len(big) >= 2:
            for m_id in big[:2]:
                fm = _attached_fibula(labels == m_id)
                if fm is not None:
                    f_id = int(labels.max()) + 1
                    labels[fm] = f_id
                    big.append(f_id)
                    fibula_of = (m_id, f_id)
                    log.info("knee scan: a thin bone fused to one of the main bones was found (fibula) - it is kept apart from the tibia")
                    break
            cnt = np.bincount(labels.ravel(), minlength=int(labels.max()) + 1)
        pts_all = {l: _points(labels, l, c) for l in big}
        cnt_d = {l: int(cnt[l]) for l in big}
        n_parts = {}
        if getattr(cfg, "merge_epiphyses", True):
            skip = set(fibula_of[1:]) if fibula_of else set()
            for m_id, f_id in _merge_epiphyses({k: v for k, v in pts_all.items() if k not in skip},
                                               {k: v for k, v in cnt_d.items() if k not in skip}).items():
                labels[labels == f_id] = m_id
                pts_all[m_id] = np.vstack([pts_all[m_id], pts_all.pop(f_id)])
                cnt_d[m_id] += cnt_d.pop(f_id)
                big.remove(f_id)
                n_parts[m_id] = 2
            if n_parts:
                log.info("knee scan: %d epiphysis piece(s) separated by the growth plate were joined to their bone", len(n_parts))
        names_by_id, notes, naming, det = _name_knee(pts_all, cnt_d, fibula_of, getattr(cfg, "femur_towards", "auto"))
        info["epiphyses_joined"] = len(n_parts)
        for msg in notes:
            log.warning("knee scan: %s", msg)
        user_names = None if isinstance(cfg.bone_names, str) else [b for b in cfg.bone_names if b in KNEE_ORDER]
        want = list(getattr(cfg, "bones", None) or ["femur", "tibia"])
        inv = {v: k for k, v in names_by_id.items()}
        if naming == "unverified" and user_names and len(user_names) >= 2 and user_names[:2] != ["femur", "tibia"]:
            inv["femur"], inv["tibia"] = inv["tibia"], inv["femur"]          # user says: the larger piece is the tibia
            names_by_id = {v: k for k, v in inv.items()}
            naming = "by size, order given in bone_names"
        info["landmarks"] = {nm: pts_all[l].mean(0).tolist() for l, nm in names_by_id.items()}
        analysed = [inv[nm] for nm in KNEE_ORDER if nm in inv and nm in want]
        info["anatomy"], side = _anatomy(pts_all, names_by_id, analysed, True, det.get("flexion_deg"))
        info["bones_found"] = [nm for nm in KNEE_ORDER if nm in inv]
        info["knee"] = {**det, **(side or {"handedness": None}),
                        "other_small_bones": int(sum(1 for l in big if l not in names_by_id))}
        log.info("knee scan: names %s | bend of the knee %.0f deg | fibula: %s | patella: %s", naming, det.get("flexion_deg", float("nan")),
                 det.get("fibula") or "not found", det.get("patella") or "not found")
        others = [l for l in big if l not in analysed]
        big = analysed
    info["naming"] = naming
    lut = np.zeros(int(labels.max()) + 1, np.uint8)
    for i, l in enumerate(big, start=1):
        lut[l] = i
    lut_all = lut.copy()                       # the other pieces get numbers of their own: their surroundings are not "this bone"
    for j, l in enumerate(others[:250 - len(big)], start=len(big) + 1):
        lut_all[l] = j
    labels_all = lut_all[labels]
    labels = lut[labels]
    stats = cc3d.statistics(labels)
    if cfg.bone_order == "length" and len(big) > 1 and not knee:
        ext = []
        for i in range(1, len(big) + 1):                      # length = extent along the main axis
            pts = np.argwhere(labels == i)[::7].astype(float)
            w = np.linalg.eigvalsh(np.cov((pts - pts.mean(0)).T))
            ext.append(np.sqrt(w[-1]))
        perm = np.argsort(ext)[::-1]
        lut = np.zeros(len(big) + 1, np.uint8)
        for new_i, old in enumerate(perm, start=1):
            lut[old + 1] = new_i
        labels = lut[labels]
        stats = cc3d.statistics(labels)
    # every coarse cell -> nearest bone (used to attribute voxels and reference masks)
    if cfg.bone_order == "length" and len(big) > 1 and not knee:
        labels_all = labels
    piece_names = {i: (names_by_id.get(l) if knee else None) for i, l in enumerate(list(big) + others[:250 - len(big)], start=1)}
    info["_pieces"] = (labels_all.copy(), piece_names)        # coarse map of all pieces, for the overview figure (not written to run.json)
    idx = ndi.distance_transform_edt(labels_all == 0, return_distances=False, return_indices=True)
    nearest = labels_all[tuple(idx)]
    del idx, labels_all
    pad = int(np.ceil(cfg.vox(cfg.closing_radius))) + 4
    rois = []
    for i in range(1, len(big) + 1):
        bb = stats["bounding_boxes"][i]
        sl, faces = [], []
        for ax, s_ in enumerate(bb):
            a, b = s_.start * c - pad, s_.stop * c + pad
            if a <= 0:
                a = 0; faces.append((ax, 0))
            if b >= vol.shape[ax]:
                b = vol.shape[ax]; faces.append((ax, 1))
            sl.append(slice(int(a), int(b)))
        if knee:
            name = names_by_id[big[i - 1]]
        else:
            name = cfg.bone_names[i - 1] if (not isinstance(cfg.bone_names, str) and i - 1 < len(cfg.bone_names)) \
                else f"bone_{i}"
        rois.append(BoneROI(i, name, tuple(sl), int(stats["voxel_counts"][i]), faces,
                            parts=(n_parts.get(big[i - 1], 1) if knee else 1)))
        log.info("bone %d (%s): bbox %s", i, name, [(s_.start, s_.stop) for s_ in sl])
    info["bones"] = [r.name for r in rois]
    info["_labels"] = labels                       # coarse map of the analysed bones, all their pieces (not written to run.json)
    if not knee and rois:
        pts_all = {r.index: _points(labels, r.index, c) for r in rois}
        info["anatomy"] = _anatomy(pts_all, {r.index: r.name for r in rois}, [r.index for r in rois], False)[0]
        want = getattr(cfg, "bones", None)
        if want:                                                  # analyse only the bones asked for
            rois = [r for r in rois if r.name in want]
    return rois, nearest, c, info


def upsample_labels(nearest, c, roi_bbox, shape):
    """Coarse bone-index map -> full resolution inside a bounding box."""
    if c == 1:
        return nearest[roi_bbox]
    csl = tuple(slice(s.start // c, -(-s.stop // c)) for s in roi_bbox)
    lab = nearest[csl]
    for ax in range(3):
        lab = np.repeat(lab, c, axis=ax)
    off = tuple(slice(s.start - (s.start // c) * c, s.start - (s.start // c) * c + (s.stop - s.start))
                for s in roi_bbox)
    lab = lab[off]
    if lab.shape != tuple(shape):       # volume size not a multiple of c -> edge padding
        lab = np.pad(lab, [(0, b - l) for b, l in zip(shape, lab.shape)], mode="edge")
    return lab


def init_labels(vol, roi: BoneROI, nearest, c, cfg, be, parts=None):
    """Label volume of one bone's bounding box: BONE (this bone, largest
    component), OTHER (other bones and detached fragments), 0 elsewhere.
    Detached bone specks below ``min_bone_fragment`` are discarded: they are
    segmentation noise and would otherwise fragment the pore space."""
    blk = binarize(np.asarray(vol[roi.bbox]), cfg.bone_value)
    n_all = int(blk.sum())
    mine = upsample_labels(nearest, c, roi.bbox, blk.shape) == roi.index
    mine &= blk
    if parts is not None and roi.parts > 1:
        # bone made of several pieces (epiphysis + shaft): every piece that the coarse map assigns to it
        core = upsample_labels(parts, c, roi.bbox, blk.shape) == roi.index
        core &= blk
        lab, n = be.label(core, 26)
        cnts = cc3d.statistics(lab)["voxel_counts"]
        keep = np.flatnonzero(cnts[1:] >= 0.01 * cnts[1:].max()) + 1 if n else np.zeros(0, int)
        main = np.isin(lab, keep)
        be.release(lab)
        del core
    else:
        main = largest_component(mine, be)
    del mine
    blk = remove_small(blk, max(int(cfg.vox3(cfg.min_bone_fragment)), 1), be)
    n_speck = n_all - int(blk.sum())
    comp = np.zeros(blk.shape, np.uint8)
    comp[blk] = OTHER
    comp[main] = BONE
    return comp, n_speck


# ------------------------------------------------------------------------ envelope
def _outside(closed, be=None):
    """Background components (6-connectivity) that reach the array border."""
    if be is None:
        lab = cc3d.connected_components(~closed, connectivity=6)
    else:
        lab, _ = be.label(~closed, 6)
    border = set()
    for ax in range(3):
        for side in (0, -1):
            sl = [slice(None)] * 3
            sl[ax] = side
            border.update(np.unique(lab[tuple(sl)]).tolist())
    border.discard(0)
    lut = np.zeros(int(np.max(lab)) + 1, bool)
    lut[list(border)] = True
    out = lut[lab]
    if be is not None:
        be.release(lab)
    return out


def _enclosed(closed, ext, main, be):
    """The void enclosed by ``closed`` that belongs to the bone ``main``.

    A pore space is bounded by its bone.  Enclosed void that does not touch
    the analysed bone - a pocket between the wall of the scanned region and a
    speck of debris, the inside of something that is not this bone - is not
    part of it and is left outside.  (Everything the closing of the bone
    encloses touches the bone, so nothing of the pore system is lost.)"""
    inside = ~_outside(closed, be)
    inside &= ext
    if not inside.any():
        return inside
    lab, n = be.label(inside, 26)
    near = _shift_max(np, main.view(np.uint8), _NB26).view(bool)
    touching = np.unique(lab[near])
    lut = np.zeros(n + 1, bool)
    lut[touching[touching > 0]] = True
    n_drop = int(n - lut.sum())
    if n_drop:
        inside &= lut[lab]
    be.release(lab)
    return inside


def _slice_fill_count(closed, axis, ext, inside, write=False):
    """2D hole filling of every section of ``closed`` perpendicular to ``axis``.
    Counts the exterior voxels this would add to ``inside``; with ``write`` the
    filled sections are stored in ``closed``."""
    gain = 0
    for i in range(closed.shape[axis]):
        sl = [slice(None)] * 3
        sl[axis] = i
        sl = tuple(sl)
        sec = closed[sl]
        if not sec.any():
            continue
        f = ndi.binary_fill_holes(sec)
        if write:
            closed[sl] = f
        else:
            f &= ext[sl]
            f &= ~inside[sl]
            gain += int(f.sum())
    return gain


def _long_array_axis(mask):
    """Array axis closest to the long axis of the object in ``mask``."""
    st = int(max(1, np.ceil((mask.size / 2e6) ** (1 / 3))))
    p = np.argwhere(mask[::st, ::st, ::st]).astype(float)
    if len(p) < 10:
        return 0
    w, v = np.linalg.eigh(np.cov((p - p.mean(0)).T))
    return int(np.argmax(np.abs(v[:, 2])))


def envelope_stability(comp, r, be: Backend, f=4, wall=None, fill_axis=None, lids=None):
    """Leak check for the envelope, on a coarse copy of the bone.

    If the pore system has an opening wider than the closing ball, part of it
    is reached from outside and is lost.  Such a leak shows up as a jump of
    the enclosed void when the ball is made larger, whereas a sealed bone
    gains almost nothing.  Returns the relative growth of the enclosed void
    between ``r`` and ``1.5 r`` (0 = stable).  ``wall``, ``fill_axis`` and
    ``lids`` repeat the sealing of cut bones that :func:`tissue_envelope`
    applied (solid edge of the scanned region, filled cross-sections, lids on
    the faces of the volume) - without them a bone that leaves the volume is
    an open tube in this check and raises a false alarm."""
    shp = [n // f for n in comp.shape]
    if min(shp) < 4:
        return 0.0
    frac = np.empty(shp, np.float32)
    step = max(64 // f, 1)
    for i in range(0, shp[0], step):
        j = min(i + step, shp[0])
        frac[i:j] = (comp[i * f:j * f, :shp[1] * f, :shp[2] * f] == BONE) \
            .reshape(j - i, f, shp[1], f, shp[2], f).mean(axis=(1, 3, 5), dtype=np.float32)
    anyb, half = np.pad(frac > 0, 2), np.pad(frac >= 0.5, 2)
    del frac
    wc = None
    if wall is not None:
        wc = np.pad(ndi.binary_dilation(wall[:shp[0] * f:f, :shp[1] * f:f, :shp[2] * f:f], iterations=2), 2)
    vols = []
    for rr in (r, 1.5 * r):
        closed = be.closing(anyb, max(rr / f, 1.0))
        closed |= anyb
        if wc is not None:
            closed |= wc
        for ax, side in (lids or []):                 # the arrays are padded by 2 cells
            sl = [slice(None)] * 3
            sl[ax] = 2 if side == 0 else closed.shape[ax] - 3
            closed[tuple(sl)] = ndi.binary_fill_holes(closed[tuple(sl)])
        if fill_axis is not None:
            _slice_fill_count(closed, fill_axis, None, None, write=True)
        ins = ~_outside(closed) & ~half
        if wc is not None:
            ins &= ~wc
        vols.append(int(np.count_nonzero(ins)))
    return float((vols[1] - vols[0]) / max(vols[1], 1))


def tissue_envelope(comp, roi: BoneROI, cfg, be: Backend, wall=None):
    """Mark the void enclosed by the bone as ``VOID`` (in place).

    The bone is closed with a ball of radius ``closing_radius`` (seals the
    mouths of the pore system) and everything not reachable from the border
    is "inside".  Bones that are not closed shells are sealed first:

    * cut by a face of the volume: virtual lid (2D-filled section) on that face;
    * cut by the edge of the scanned region (``wall``, the padding of a
      re-oriented or cylindrical reconstruction): the wall is solid;
    * sawn open or broken, with the marrow cavity exposed: the sections
      perpendicular to the long axis are filled in 2D (``envelope_slice_fill``).
      In a section the cortex is a closed ring even when the tube is open at
      its end.  Used only if it encloses clearly more than the closing alone.

    Returns a dict describing what was applied."""
    r = cfg.vox(cfg.closing_radius)
    main = comp == BONE
    closed = be.closing(main, r)
    closed |= main
    info = {"lids": [], "scan_edge_closed": False, "open_end_sealed": False, "slice_fill_axis": None, "slice_fill_gain": 0.0}
    if cfg.cap_truncated:
        for ax, side in roi.faces:
            sl = [slice(None)] * 3
            sl[ax] = 0 if side == 0 else comp.shape[ax] - 1
            face = closed[tuple(sl)]
            if face.any():
                closed[tuple(sl)] = ndi.binary_fill_holes(face)
                info["lids"].append((ax, side))
    if wall is not None and wall.any():
        # the noise filter dims the last voxels of a bone at the edge of the scan: let the wall reach over that gap
        wall = be.dilate(wall, 3.0)
        info["scan_edge_closed"] = bool((main & wall).any())
        closed |= wall
    else:
        wall = None
    ext = comp == EXTERIOR
    if wall is not None:
        ext &= ~wall
    inside = _enclosed(closed, ext, main, be)
    mode = getattr(cfg, "envelope_slice_fill", "auto")
    mode = str(mode).lower() if not isinstance(mode, bool) else mode
    if mode not in (False, "false", "off", "no"):
        axis = _long_array_axis(main)
        gain = _slice_fill_count(closed, axis, ext, inside)
        base = max(int(inside.sum()), 1)
        info["slice_fill_gain"] = float(gain / base)
        if mode in (True, "true", "on", "yes") or gain > float(getattr(cfg, "slice_fill_min_gain", 0.03)) * base:
            _slice_fill_count(closed, axis, None, None, write=True)
            inside = _enclosed(closed, ext, main, be)
            info.update(open_end_sealed=True, slice_fill_axis=axis)
    del closed, main, ext
    comp[inside] = VOID
    return info


# --------------------------------------------------------------------------- pores
def _touching(labels, micro, big):
    """Labels of ``micro`` components that are 26-adjacent to ``big``."""
    near = _shift_max(np, big.view(np.uint8), _NB26).view(bool)
    near &= micro
    return np.unique(labels[near])


def auto_macro_threshold(diam, cfg):
    """Pore-diameter threshold (voxels) separating a pore network from macro
    voids, from the local-thickness spectrum (``diam`` = local diameters of a
    sample of void voxels).

    The spectrum is weighted by 1/d^2 (~ length-weighted, so many thin pores
    are not swamped by the volume of a cavity).  The threshold is put in the
    widest empty gap of the log-diameter histogram; without a gap, Otsu's
    criterion is used with a warning; a unimodal spectrum is not split."""
    d = np.asarray(diam, float)
    d = d[d > 0]
    if d.size == 0:
        return np.inf, {"method": "none (no void)"}
    edges = np.arange(0, np.log2(max(d.max(), 2.0)) + 0.26, 0.25)
    h, _ = np.histogram(np.log2(d), bins=edges, weights=1.0 / d ** 2)
    hv, _ = np.histogram(np.log2(d), bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    info = {"log2_edges": edges.tolist(), "hist_len_weighted": h.tolist(), "hist_vol_weighted": hv.tolist()}
    occ = hv > 1e-4 * hv.sum()
    idx = np.nonzero(occ)[0]
    best = None
    if len(idx) > 1:
        gaps = np.diff(idx)
        g = int(np.argmax(gaps))
        if gaps[g] >= 4:  # >= one octave without any pore
            lo, hi = edges[idx[g] + 1], edges[idx[g + 1]]
            best = 2 ** (0.5 * (lo + hi))
            info.update(method="gap", gap_log2=[float(lo), float(hi)])
    if best is None:
        w = h / h.sum()
        mu = np.cumsum(w * centers)
        om = np.cumsum(w)
        with np.errstate(divide="ignore", invalid="ignore"):
            sb = (mu[-1] * om - mu) ** 2 / (om * (1 - om))
        k = int(np.nanargmax(sb[:-1]))
        best = 2 ** edges[k + 1]
        eta = float(sb[k] / np.sum(w * (centers - mu[-1]) ** 2))
        info.update(method="otsu", separability=eta)
        if eta < 0.6 or d.max() < 4 * np.median(d):
            log.warning("pore-size spectrum is not clearly bimodal (eta=%.2f) - no macro void "
                        "separated; set `macro_threshold` explicitly if needed", eta)
            info.update(method="none (unimodal)")
            return np.inf, info
        log.warning("no clear gap in the pore-size spectrum - Otsu threshold used (eta=%.2f); "
                    "consider fixing `macro_threshold` for the whole study", eta)
    return float(best), info


def spectrum(diam):
    """Volume-weighted log2 histogram of local pore diameters (for the QC figure)."""
    d = np.asarray(diam, float)
    d = d[d > 0]
    if d.size == 0:
        return {}
    edges = np.arange(0, np.log2(max(d.max(), 2.0)) + 0.26, 0.25)
    hv, _ = np.histogram(np.log2(d), bins=edges)
    return {"log2_edges": edges.tolist(), "hist_vol_weighted": hv.tolist()}


def label_moments(coords, lab, n):
    """Centroids and principal semi-axes of labelled voxel sets (vectorised)."""
    cnt = np.bincount(lab, minlength=n + 1).astype(float)
    cnt[cnt == 0] = 1
    mean = np.stack([np.bincount(lab, weights=coords[:, i], minlength=n + 1) / cnt for i in range(3)], 1)
    cc = coords - mean[lab]
    cov = np.zeros((n + 1, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            v = np.bincount(lab, weights=cc[:, i] * cc[:, j], minlength=n + 1) / cnt
            cov[:, i, j] = cov[:, j, i] = v
    cov += np.eye(3) / 12.0  # second moment of a voxel
    w, v = np.linalg.eigh(cov)
    semi = np.sqrt(5.0 * np.clip(w[:, ::-1], 0, None))  # ellipsoid semi-axes a>=b>=c
    major = v[:, :, 2]
    return mean, semi, major


def classify_pores(comp, roi, cfg, be: Backend):
    """Classify the ``VOID`` voxels of ``comp`` (in place).

    Returns ``lt`` (SparseMap: local-thickness radius, voxels, at the voxels of
    the pore network), a per-component table and an info dict."""
    info = {}
    vs = cfg.voxel_size
    void = comp == VOID
    info["void_voxels"] = int(void.sum())
    if not void.any():
        return SparseMap(np.zeros(0, np.uint32), np.zeros(0, np.float32), comp.shape), pd.DataFrame(), \
            {**info, "macro_threshold_vox": np.inf, "macro_threshold_info": {"method": "none (no void)"}}
    # ---- local thickness of the whole void (sparse); spheres may extend into
    # the exterior at the mouths, but never into bone
    free = (comp != BONE) & (comp != OTHER)
    lt = be.local_thickness_sparse(void, free=free, cap=cfg.vox(cfg.thickness_cap))
    del free
    pidx = flat_index(void)
    del void
    sub = lt[::max(1, len(lt) // 4_000_000)]
    info["spectrum"] = spectrum(2.0 * sub)
    # ---- optional macro void: cavities wider than a threshold
    thr = cfg.macro_threshold
    if thr is None or thr is False or (isinstance(thr, str) and thr.lower() in ("none", "off", "false")):
        T, tinfo = np.inf, {"method": "none (whole pore space analysed)"}
    elif isinstance(thr, str) and thr.lower() == "auto":
        T, tinfo = auto_macro_threshold(2.0 * sub, cfg)
    else:
        T, tinfo = cfg.vox(thr), {"method": "user"}
    info["macro_threshold_vox"] = T
    info["macro_threshold_info"] = tinfo
    flat = comp.reshape(-1)
    if np.isfinite(T):
        flat[pidx[lt >= T / 2.0]] = MACRO
    # ---- thin films: residues of the closing (and of the macro split) coating
    # the outer surface / cavity wall.  A film is thinner than the smallest
    # pore that can be resolved and hangs on the exterior or the macro void.
    big = (comp == EXTERIOR) | (comp == MACRO)
    tmin = cfg.vox(cfg.min_pore_diameter) / 2.0
    n_film = 0
    if tmin > 0:
        thin = np.zeros(comp.shape, bool)
        sel = (lt < tmin) & (flat[pidx] == VOID)
        thin.reshape(-1)[pidx[sel]] = True
        del sel
        if thin.any():
            thin &= be.dilate(big, tmin + 1.5)
            tl, tn = be.label(thin, 26)
            hit = np.zeros(tn + 1, bool)
            hit[_touching(tl, thin, big)] = True
            hit[0] = False
            film = hit[tl]
            be.release(tl)
            del tl
            n_film = int(film.sum())
            comp[film] = EXCLUDED
            del film
        del thin
    info["film_voxels"] = n_film
    # ---- connected components of the remaining void
    micro = comp == VOID
    labels, n = be.label(micro, 26)
    st = cc3d.statistics(labels)
    counts = st["voxel_counts"].astype(np.int64)
    t_macro = np.zeros(n + 1, bool); t_ext = np.zeros(n + 1, bool)
    if np.isfinite(T):
        t_macro[_touching(labels, micro, comp == MACRO)] = True
    t_ext[_touching(labels, micro, comp == EXTERIOR)] = True
    is_open = t_macro | t_ext
    # open components must reach deeper than min_pore_depth below the surface
    deep = ~be.dilate(big, cfg.vox(cfg.min_pore_depth))
    del big
    deep &= micro
    has_deep = np.zeros(n + 1, bool)
    has_deep[np.unique(labels[deep])] = True
    del deep
    cls = np.full(n + 1, CANAL, np.uint8)
    cls[(~is_open) & (counts <= cfg.vox3(cfg.closed_pore_max_volume))] = LACUNA
    rough = is_open & ~has_deep
    cls[rough] = EXCLUDED
    noise = counts < cfg.vox3(cfg.min_pore_volume)
    cls[noise] = EXCLUDED
    cls[0] = 0
    pos = np.flatnonzero(micro)
    del micro
    lab = np.asarray(labels).reshape(-1)[pos] if not isinstance(labels, np.memmap) else labels.reshape(-1)[pos]
    lab = np.asarray(lab)
    be.release(labels)
    del labels
    flat[pos] = cls[lab]
    # ---- component table (pore-network components and closed pores)
    off = np.array([s.start for s in roi.bbox], float)
    keep = np.nonzero((cls == CANAL) | (cls == LACUNA))[0]
    cen = np.asarray(st["centroids"], float)
    bbs = st["bounding_boxes"]
    ext = np.array([[s.stop - s.start for s in bbs[k]] for k in keep], float).reshape(-1, 3)
    tab = pd.DataFrame({
        "bone": roi.name, "component": keep,
        "class": np.where(cls[keep] == CANAL, "network", "closed"),
        "volume": counts[keep] * vs ** 3,
        "z": (cen[keep, 0] + off[0]) * vs, "y": (cen[keep, 1] + off[1]) * vs, "x": (cen[keep, 2] + off[2]) * vs,
        "extent_z": ext[:, 0] * vs, "extent_y": ext[:, 1] * vs, "extent_x": ext[:, 2] * vs,
        "touches_macro": t_macro[keep], "touches_exterior": t_ext[keep],
    })
    tab["equiv_diameter"] = (6 * tab.volume / np.pi) ** (1 / 3)
    # shape of the closed pores from second moments (they are small: cheap)
    for col in ("semi_a", "semi_b", "semi_c", "elongation", "flatness"):
        tab[col] = np.nan
    selc = cls[lab] == LACUNA
    if selc.any():
        p = pos[selc]
        z, rem = np.divmod(p, comp.shape[1] * comp.shape[2])
        y, x = np.divmod(rem, comp.shape[2])
        mean, semi, major = label_moments(np.stack([z, y, x], 1).astype(np.float64), lab[selc], n)
        m = (tab["class"] == "closed").values
        k = keep[m]
        tab.loc[m, "semi_a"] = semi[k, 0] * vs; tab.loc[m, "semi_b"] = semi[k, 1] * vs; tab.loc[m, "semi_c"] = semi[k, 2] * vs
        tab.loc[m, "elongation"] = semi[k, 0] / np.maximum(semi[k, 1], 1e-9)
        tab.loc[m, "flatness"] = semi[k, 1] / np.maximum(semi[k, 2], 1e-9)
    info.update(n_components=int(n), n_noise=int(noise[1:].sum()),
                noise_voxels=int(counts[1:][noise[1:]].sum()),
                n_roughness=int((rough[1:] & ~noise[1:]).sum()),
                roughness_voxels=int(counts[1:][rough[1:] & ~noise[1:]].sum()))
    # ---- sparse local thickness restricted to the analysed network
    in_net = flat[pidx] == CANAL
    net = SparseMap(pidx[in_net], lt[in_net], comp.shape)
    if np.isfinite(T) and (comp == MACRO).any() and in_net.any():
        # with a macro void, pore radii must not be inflated by spheres centred
        # in the cavity: measure the network on its own (centres inside the
        # network, spheres free to extend into the cavity / exterior)
        del lt, pidx
        phase = comp == CANAL
        free = (comp != BONE) & (comp != OTHER)
        net = SparseMap(flat_index(phase), be.local_thickness_sparse(phase, free=free, cap=cfg.vox(cfg.thickness_cap)),
                        comp.shape)
    return net, tab, info
