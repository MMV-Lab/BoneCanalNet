"""Synthetic humerus / radius / ulna phantom with a known canal network.

The phantom is used to *validate* the pipeline: every quantity the pipeline
reports (canal length, radius, orientation classes, loops, transcortical
connections, lacuna count, compartment volumes) has a known ground truth.

Geometry (axis 0 = proximo-distal):
  * three hollow tubes with closed (capped) joint ends and truncated far ends
  * canals laid out on a jittered cylindrical lattice inside each cortex:
      - longitudinal canals   (along the bone axis, "Haversian-like")
      - circumferential canals(arcs joining neighbouring longitudinal canals)
      - radial canals         (to the endosteal or the periosteal surface,
                               "Volkmann-like"/transcortical)
  * small closed spheres mimicking osteocyte lacunae
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import edt as _edt
import networkx as nx
import numpy as np
import tifffile
from scipy import ndimage as ndi

FULL_SHAPE = (1664, 826, 720)

# name: (z_start, z_end, cap_at, cy, cx, R_out, thickness) in fractions of the
# full-scale volume (lengths in full-scale voxels, scaled by f = Z/1664)
BONES = {
    "humerus": dict(z=(0.00, 0.50), cap="end", cy=0.50, cx=0.40, R=120, t=48, bow=10),
    "ulna": dict(z=(0.42, 1.00), cap="start", cy=0.66, cx=0.80, R=70, t=30, bow=-6),
    "radius": dict(z=(0.55, 1.00), cap="start", cy=0.30, cx=0.50, R=62, t=27, bow=5),
}


@dataclass
class PhantomParams:
    shape: tuple = (832, 413, 360)
    seed: int = 0
    r_long: float = 3.0          # canal radii (voxels)
    r_circ: float = 2.0
    r_rad: float = 2.5
    dz: float = 30.0             # lattice spacing along the axis (voxels)
    dc: float = 25.0             # lattice spacing around the circumference
    p_long: float = 0.80         # probability that a lattice edge exists
    p_circ: float = 0.25
    p_endo: float = 0.12         # radial canal to the marrow cavity
    p_peri: float = 0.10         # radial canal to the periosteal surface
    jitter: float = 3.0          # node jitter (voxels)
    r_lacuna: float = 1.6
    lacuna_density: float = 2e-4  # per cortex voxel
    noise: float = 0.0           # fraction of voxels flipped (segmentation noise)
    canal_scale: dict = field(default_factory=dict)  # per-bone multipliers


def _profile(z, z0, z1, cap, R, t, caplen):
    """Outer / inner radius of the tube at slice z (0 where bone is absent)."""
    Ro = np.where((z >= z0) & (z < z1), float(R), 0.0)
    Ri = np.where((z >= z0) & (z < z1), float(R - t), 0.0)
    if cap == "end":
        u = (z - (z1 - caplen)) / caplen
    elif cap == "start":
        u = ((z0 + caplen) - z) / caplen
    else:
        return Ro, Ri
    inside = (u > 0) & (u <= 1)
    Ro = np.where(inside, R * np.sqrt(np.clip(1 - u ** 2, 0, 1)), Ro)
    ui = np.clip(u * caplen / max(caplen - t, 1e-6), 0, 1)
    Ri = np.where(inside, (R - t) * np.sqrt(np.clip(1 - ui ** 2, 0, 1)), Ri)
    Ri = np.minimum(Ri, np.maximum(Ro - t * 0.999, 0))
    return Ro, Ri


def _draw(points, shape, radius):
    """Rasterise centre-line points (sub-voxel coordinates) as tubes of a given
    radius: a voxel is inside if its centre is within ``radius`` of the line."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, float)
    img = np.ones(shape, dtype=bool)
    p = np.round(points).astype(int)
    ok = np.all((p >= 0) & (p < np.array(shape)), axis=1)
    p = p[ok]
    img[p[:, 0], p[:, 1], p[:, 2]] = False
    cand = np.argwhere(_edt.edt(img, parallel=0) <= radius + 1.5)
    d, _ = cKDTree(points).query(cand, k=1, distance_upper_bound=radius + 2)
    out = np.zeros(shape, bool)
    c = cand[d <= radius]
    out[c[:, 0], c[:, 1], c[:, 2]] = True
    return out


def _polyline(pts, step=0.4):
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    out = [pts[:1]]
    for a, b, L in zip(pts[:-1], pts[1:], seg):
        n = max(int(np.ceil(L / step)), 1)
        tt = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + (b - a) * tt)
    return np.vstack(out), float(seg.sum())


def make_phantom(params: PhantomParams | None = None, out_dir=None, name="phantom"):
    """Create the phantom.  Returns ``(volume uint8, labels uint8, truth dict)``.

    ``labels``: 0 exterior, 1 bone, 2 marrow cavity, 3 canal, 4 lacuna;
    the bone index is stored in the upper bits ``labels // 16`` (1..3).
    """
    P = params or PhantomParams()
    rng = np.random.default_rng(P.seed)
    Z, Y, X = P.shape
    f = Z / FULL_SHAPE[0]
    vol = np.zeros(P.shape, np.uint8)
    lab = np.zeros(P.shape, np.uint8)
    truth = {"params": asdict(P), "bones": {}}

    for bi, (bname, B) in enumerate(BONES.items(), start=1):
        mult = P.canal_scale.get(bname, {})
        z0, z1 = int(round(B["z"][0] * Z)), int(round(B["z"][1] * Z))
        R, t = B["R"] * f, B["t"] * f
        caplen = 1.2 * R
        zz = np.arange(Z, dtype=float)
        Ro, Ri = _profile(zz, z0, z1, B["cap"], R, t, caplen)
        cy = B["cy"] * Y + B["bow"] * f * np.sin(np.pi * (zz - z0) / max(z1 - z0, 1))
        cx = B["cx"] * X + 0.5 * B["bow"] * f * np.sin(np.pi * (zz - z0) / max(z1 - z0, 1))
        # ---- local bounding box
        pad = int(np.ceil(R + 6))
        y0, y1 = max(int(cy.min()) - pad, 0), min(int(cy.max()) + pad + 1, Y)
        x0, x1 = max(int(cx.min()) - pad, 0), min(int(cx.max()) + pad + 1, X)
        sub = (z1 - z0, y1 - y0, x1 - x0)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        rho = np.empty(sub, np.float32)
        for k, z in enumerate(range(z0, z1)):
            rho[k] = np.hypot(yy - cy[z], xx - cx[z])
        solid = rho < Ro[z0:z1, None, None]
        marrow = rho < Ri[z0:z1, None, None]
        cortex = solid & ~marrow

        # ---- canal lattice (shaft only)
        zs0 = z0 + (caplen + 8 if B["cap"] == "start" else 14)
        zs1 = z1 - (caplen + 8 if B["cap"] == "end" else 14)
        rows = np.arange(zs0, zs1, P.dz * mult.get("dz", 1.0))
        rho_m = R - t / 2
        n_a = max(int(round(2 * np.pi * rho_m / (P.dc * mult.get("dc", 1.0)))), 4)
        alpha = 2 * np.pi * np.arange(n_a) / n_a
        nj, nk = len(rows), n_a
        jz = rows[:, None] + rng.uniform(-P.jitter, P.jitter, (nj, nk))
        ja = alpha[None, :] + rng.uniform(-P.jitter, P.jitter, (nj, nk)) / rho_m
        jr = rho_m + rng.uniform(-P.jitter, P.jitter, (nj, nk)) * 0.5

        def xyz(z, a, r):
            zi = np.clip(np.round(z).astype(int), 0, Z - 1)
            return np.stack([z - z0, cy[zi] + r * np.sin(a) - y0, cx[zi] + r * np.cos(a) - x0], -1)

        G = nx.Graph()
        pts = {"long": [], "circ": [], "rad": []}
        length = {"long": 0.0, "circ": 0.0, "rad": 0.0}
        count = {"long": 0, "circ": 0, "rad": 0}
        rmul = mult.get("radius", 1.0)
        radii = {"long": P.r_long * rmul, "circ": P.r_circ * rmul, "rad": P.r_rad * rmul}
        for j in range(nj):
            for k in range(nk):
                if j + 1 < nj and rng.random() < P.p_long:
                    tt = np.linspace(0, 1, 8)
                    p, L = _polyline(xyz(jz[j, k] + (jz[j + 1, k] - jz[j, k]) * tt,
                                         ja[j, k] + (ja[j + 1, k] - ja[j, k]) * tt,
                                         jr[j, k] + (jr[j + 1, k] - jr[j, k]) * tt))
                    pts["long"].append(p); length["long"] += L; count["long"] += 1
                    G.add_edge((j, k), (j + 1, k), kind="long", length=L)
                k2 = (k + 1) % nk
                if rng.random() < P.p_circ * mult.get("p_circ", 1.0):
                    a1, a2 = ja[j, k], ja[j, k2] + (2 * np.pi if k2 == 0 else 0)
                    tt = np.linspace(0, 1, 16)
                    p, L = _polyline(xyz(jz[j, k] + (jz[j, k2] - jz[j, k]) * tt,
                                         a1 + (a2 - a1) * tt,
                                         jr[j, k] + (jr[j, k2] - jr[j, k]) * tt))
                    pts["circ"].append(p); length["circ"] += L; count["circ"] += 1
                    G.add_edge((j, k), (j, k2), kind="circ", length=L)
                u = rng.random()
                pe, pp = P.p_endo * mult.get("p_rad", 1.0), P.p_peri * mult.get("p_rad", 1.0)
                for side, hit in (("endo", u < pe), ("peri", pe <= u < pe + pp)):
                    if not hit:
                        continue
                    r_end = (R - t - 3) if side == "endo" else (R + 3)
                    r_surf = (R - t) if side == "endo" else R
                    tt = np.linspace(0, 1, 6)
                    p, _ = _polyline(xyz(np.full(6, jz[j, k]), np.full(6, ja[j, k]),
                                         jr[j, k] + (r_end - jr[j, k]) * tt))
                    L = abs(r_surf - jr[j, k])  # length inside the cortex only
                    pts["rad"].append(p); length["rad"] += L; count["rad"] += 1
                    G.add_edge((j, k), (side, j, k), kind="rad", length=L)

        canal = np.zeros(sub, bool)
        for kind in pts:
            if pts[kind]:
                canal |= _draw(np.vstack(pts[kind]), sub, radii[kind])
        canal_in_cortex = canal & cortex

        # ---- lacunae: closed spheres away from canals and surfaces
        free = _edt.edt(cortex & ~canal, parallel=0) > (P.r_lacuna + 2.5)
        cand = np.argwhere(free)
        n_lac = int(P.lacuna_density * cortex.sum() * mult.get("lacunae", 1.0))
        lac_pts = []
        if n_lac and len(cand):
            sel = cand[rng.choice(len(cand), size=min(n_lac * 4, len(cand)), replace=False)]
            keep = []
            for p in sel:  # greedy minimum-spacing selection
                if len(keep) >= n_lac:
                    break
                if len(keep) and np.min(np.linalg.norm(np.array(keep) - p, axis=1)) < 2 * P.r_lacuna + 4:
                    continue
                keep.append(p)
            lac_pts = np.array(keep)
        lac = _draw(lac_pts + rng.uniform(-0.5, 0.5, lac_pts.shape), sub, P.r_lacuna) if len(lac_pts) else np.zeros(sub, bool)

        bone = cortex & ~canal & ~lac
        sl = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        vol[sl][bone] = 1
        L_ = lab[sl]
        L_[bone] = 1 + 16 * bi
        L_[marrow & ~canal] = 2 + 16 * bi
        L_[marrow & canal] = 2 + 16 * bi
        L_[canal_in_cortex] = 3 + 16 * bi
        L_[lac] = 4 + 16 * bi

        # ---- ground truth graph statistics
        G.remove_nodes_from([n for n in G if G.degree(n) == 0])
        deg = dict(G.degree())
        comps = list(nx.connected_components(G))
        n_trans = 0
        for c in comps:
            kinds = {n[0] for n in c if isinstance(n[0], str)}
            n_trans += int({"endo", "peri"} <= kinds)
        n_deg2 = sum(1 for d in deg.values() if d == 2)
        truth["bones"][bname] = dict(
            index=bi, bbox=[[z0, z1], [y0, y1], [x0, x1]], R_out=R, thickness=t,
            radii=radii, length=length, n_segments=count,
            total_length=float(sum(length.values())),
            n_nodes=G.number_of_nodes(), n_edges=G.number_of_edges(),
            n_components=len(comps),
            n_loops=G.number_of_edges() - G.number_of_nodes() + len(comps),
            n_junctions=sum(1 for d in deg.values() if d >= 3),
            n_endpoints=sum(1 for d in deg.values() if d == 1),
            n_branches_contracted=G.number_of_edges() - n_deg2,
            n_endosteal_openings=sum(1 for n in G if n[0] == "endo"),
            n_periosteal_openings=sum(1 for n in G if n[0] == "peri"),
            n_transcortical_components=n_trans,
            n_lacunae=int(len(lac_pts)),
            lacuna_volume_vox=float(lac.sum() / max(len(lac_pts), 1)),
            volumes=dict(bone=int(bone.sum()), marrow=int(marrow.sum()),
                         canal=int(canal_in_cortex.sum()), lacunae=int(lac.sum()),
                         envelope=int(solid.sum())),
        )

    if P.noise > 0:
        flip = rng.random(P.shape) < P.noise
        vol[flip] = 1 - vol[flip]
    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(out_dir / f"{name}.tif", vol, compression="zlib")
        tifffile.imwrite(out_dir / f"{name}_truth_labels.tif", lab, compression="zlib")
        (out_dir / f"{name}_truth.json").write_text(json.dumps(truth, indent=1, default=float), encoding="utf-8")
    return vol, lab, truth


# ======================================================================================
#  Synthetic raw CT of a knee (femur, tibia, fibula, patella) with trabecular bone
# ======================================================================================
@dataclass
class KneeParams:
    shape: tuple = (300, 170, 190)     # (z, y, x) voxels
    scale: float = 1.0                 # size factor of the anatomy
    seed: int = 0
    side: str = "right"                # "left" mirrors the lateral direction
    tilt_deg: tuple = (18.0, -12.0)    # rotation of the limb in the scanner (about x, about y)
    bvtv: float = 0.34                 # bone volume fraction of the trabecular bone
    trab_sigma: float = 2.6            # texture scale of the trabecular bone (voxels)
    # regional effect: change of BV/TV in one part of one bone
    effect_bone: str = "tibia"
    effect_delta: float = 0.0          # added to the trabecular BV/TV inside the effect region
    effect_depth: float = 28.0         # region = within this distance of the joint end ...
    effect_side: str = "medial"        # ... on this side ("medial", "lateral", "all")
    wet: bool = True                   # marrow in the pores (False: air)
    noise: float = 0.05
    blur: float = 0.8
    holder: bool = True
    pad: bool = True
    growth_plate: float = 0.0          # thickness (voxels) of an unmineralised growth plate that detaches the epiphyses (0 = none)


def make_knee_ct(P: KneeParams, out_dir, name="knee"):
    """Grey-value CT of a synthetic knee.  Returns ``(ct uint16, truth)`` where
    ``truth`` holds the true bone mask, a bone-index volume and parameters.

    Anatomy (canonical frame): z proximal (femur) to distal (tibia), x anterior
    (patella), y lateral (fibula).  The femur is sawn off inside the volume
    (open marrow cavity); the tibia leaves the scanned region."""
    from scipy.special import ndtri
    rng = np.random.default_rng(P.seed)
    Z, Y, X = P.shape
    s = P.scale
    Re, Rs, t, gap = 30 * s, 17 * s, 4.5 * s, 9 * s
    Le, Lt, Ltrab = 26 * s, 34 * s, 62 * s
    zz, yy, xx = np.meshgrid(np.arange(Z, dtype=np.float32), np.arange(Y, dtype=np.float32), np.arange(X, dtype=np.float32), indexing="ij")
    cen = np.array([Z * 0.52, Y * 0.47, X * 0.45], np.float32)
    ax_, ay_ = np.radians(P.tilt_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(ax_), -np.sin(ax_)], [0, np.sin(ax_), np.cos(ax_)]])
    Ry = np.array([[np.cos(ay_), 0, np.sin(ay_)], [0, 1, 0], [-np.sin(ay_), 0, np.cos(ay_)]])
    R = (Rx @ Ry).astype(np.float32)                 # canonical (x, y, z) -> scanner
    d = np.stack([xx - cen[2], yy - cen[1], zz - cen[0]], -1)      # scanner offsets ordered (x, y, z)
    can = d @ R                                       # coordinates in the canonical frame
    cx, cy, cz = can[..., 0], can[..., 1], can[..., 2]
    del d, can, zz
    if P.side == "left":
        cy = -cy

    def bone_of_revolution(zp, rho, shrink=0.0):
        """Long bone with a rounded, widened joint end; zp = distance from the joint end."""
        cap = 0.6 * Re
        r = np.where(zp < Le, Re, np.where(zp < Le + Lt, Re + (Rs - Re) * (zp - Le) / Lt, Rs)).astype(np.float32)
        capf = np.sqrt(np.clip(1 - ((cap - zp) / cap) ** 2, 0, 1))
        r = np.where(zp < cap, r * capf, r)
        if shrink:
            return (rho < r - shrink) & (zp > shrink * 1.4)
        return (rho < r) & (zp > 0)

    grf = ndi.gaussian_filter(rng.standard_normal(P.shape).astype(np.float32), P.trab_sigma)
    grf /= grf.std()
    bone = np.zeros(P.shape, bool)
    index = np.zeros(P.shape, np.uint8)
    f_local = np.full(P.shape, P.bvtv, np.float32)
    specs = {"femur": (+1, 1), "tibia": (-1, 2)}
    L_fem = 118 * s                                   # the femur is sawn off here
    for nm, (sgn, idx) in specs.items():
        zp = sgn * cz - gap / 2
        rho = np.sqrt(cx ** 2 + cy ** 2)
        solid = bone_of_revolution(zp, rho)
        inner = bone_of_revolution(zp, rho, t)
        if nm == "femur":
            cut = zp + 0.25 * cx < L_fem               # oblique saw cut
            solid &= cut; inner &= cut
        trab_zone = inner & (zp < Ltrab)
        if P.effect_delta and nm == P.effect_bone:
            reg = trab_zone & (zp < P.effect_depth)
            if P.effect_side == "medial":
                reg &= cy < 0
            elif P.effect_side == "lateral":
                reg &= cy > 0
            f_local[reg] += P.effect_delta
        b = (solid & ~inner) | (trab_zone & (grf > ndtri(1 - np.clip(f_local, 0.02, 0.95))))
        if P.growth_plate > 0:
            b &= ~((zp > 0.85 * Le) & (zp < 0.85 * Le + P.growth_plate))     # cartilage: no bone across the whole section
        bone |= b
        index[solid] = idx
    # fibula: thin rod beside the tibia (lateral-posterior), with a small head
    fx, fy = -0.45 * Re, 1.32 * Re
    zf = -cz - gap / 2 - 0.55 * Re
    rf = np.sqrt((cx - fx) ** 2 + (cy - fy) ** 2)
    fib = ((rf < 4.2 * s) & (zf > 0)) | (((cx - fx) ** 2 + (cy - fy) ** 2 + (zf - 5 * s) ** 2) < (6.5 * s) ** 2)
    bone |= fib; index[fib] = 3
    # patella: flat ellipsoid in front of the femur
    px, pz = Re + 5 * s + 0.36 * Re, gap / 2 + 0.55 * Re
    pe = ((cx - px) / (0.36 * Re)) ** 2 + (cy / (0.62 * Re)) ** 2 + ((cz - pz) / (0.68 * Re)) ** 2
    pat_in = ((cx - px) / (0.36 * Re - 0.7 * t)) ** 2 + (cy / (0.62 * Re - 0.7 * t)) ** 2 + ((cz - pz) / (0.68 * Re - 0.7 * t)) ** 2 < 1
    pat = pe < 1
    bone |= (pat & ~pat_in) | (pat_in & (grf > ndtri(1 - P.bvtv)))
    index[pat] = 4
    # scanned region: a cylinder around the scanner axis, shortened at the distal end so the tibia is cut
    scan = np.ones(P.shape, bool)
    if P.pad:
        rr = np.sqrt((yy - Y / 2) ** 2 + (xx - X / 2) ** 2)
        scan = rr < min(Y, X) / 2 - 2
        scan[:int(3 * s) + 2] = False
    bone &= scan
    # grey values
    AIR, MARROW, HOLDER, BONE_GV = 0.10, 0.38, 0.30, 1.00
    g = np.full(P.shape, AIR, np.float32)
    if P.wet:
        soft = ndi.binary_dilation(index > 0, iterations=int(3 * s) + 1)       # marrow in the pores, soft tissue around the bones
        g[soft] = MARROW
    if P.holder:
        rr = np.sqrt((yy - Y / 2) ** 2 + (xx - X / 2) ** 2)
        g[(rr > min(Y, X) / 2 - 9) & (rr < min(Y, X) / 2 - 5)] = HOLDER        # plastic tube around the sample
    mineral = 1.0 + 0.05 * ndi.gaussian_filter(rng.standard_normal(P.shape).astype(np.float32), 12) / 0.012
    g[bone] = (BONE_GV * np.clip(mineral, 0.85, 1.15))[bone]
    g = ndi.gaussian_filter(g, P.blur)
    g += rng.normal(0, P.noise, P.shape).astype(np.float32)
    ct = np.clip(g * 20000 + 2000, 1, 65535).astype(np.uint16)
    ct[~scan] = 0
    truth = {"bone": bone, "index": index, "params": asdict(P), "rotation": R.tolist(),
             "names": {1: "femur", 2: "tibia", 3: "fibula", 4: "patella"}}
    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(out_dir / f"{name}.tif", ct)
        tifffile.imwrite(out_dir / f"{name}_truth_bone.tif", bone.astype(np.uint8), compression="zlib")
        tifffile.imwrite(out_dir / f"{name}_truth_index.tif", index, compression="zlib")
        (out_dir / f"{name}_truth.json").write_text(json.dumps({"params": truth["params"], "names": truth["names"]}, indent=1), encoding="utf-8")
    return ct, truth


# ----------------------------------------------------------------------------- joint tunnels with known answers
def make_tunnel_phantom(shape=(280, 150, 150), radius=55.0, wall=14.0, seed=0, extra=0):
    """A hollow bone (round joint end at low z, shaft leaving the volume at high z) whose wall is pierced by channels
    of known width, length and direction, for testing ``tunnels.py``.

    Returns (bone mask, truth): ``truth`` is a list of dicts with name, kind ('tunnel', 'window', 'blind tunnel', 'dimple', 'narrow',
    'groove', 'outside'), position of the opening (z, y, x), diameter and length in voxels (length = path through the
    wall along the channel).  ``extra``: this many further straight tunnels, 7 wide, in the joint region (for a
    "condition" with more tunnels)."""
    Z, Y, X = shape
    z, y, x = np.mgrid[0:Z, 0:Y, 0:X].astype(np.float32)
    cy, cx, zc = Y / 2.0, X / 2.0, radius + 25.0                      # the cap is a half sphere centred at zc; its pole lies well inside the volume

    def body(r):
        rr = np.hypot(y - cy, x - cx)
        return ((z >= zc) & (rr <= r)) | ((z < zc) & ((z - zc) ** 2 + rr ** 2 <= r * r))
    bone = body(radius) & ~body(radius - wall)
    rng = np.random.default_rng(seed)
    for _ in range(10):                                               # some struts across the cavity: a pore network with junctions
        z0, ang, w = rng.uniform(zc + 10, Z - 30), rng.uniform(0, np.pi), rng.uniform(2.5, 3.5)
        d = np.abs((y - cy) * np.cos(ang) - (x - cx) * np.sin(ang))
        bone |= body(radius - wall) & (d <= w) & (np.abs(z - z0) <= w)
    truth = []

    def surface_point(zs, ang_deg, on_cap=None):
        """Point on the outer surface and outward normal: on the shaft at height zs and angle, or on the cap at polar angle on_cap."""
        a = np.radians(ang_deg)
        if on_cap is None:
            n = np.array([0.0, np.cos(a), np.sin(a)])
            return np.array([zs, cy, cx]) + radius * n, n
        t = np.radians(on_cap)
        n = np.array([-np.cos(t), np.sin(t) * np.cos(a), np.sin(t) * np.sin(a)])
        return np.array([zc, cy, cx]) + radius * n, n

    def drill(p, n, r, depth, tilt=0.0, tilt_axis=(1.0, 0.0, 0.0), flat=False):
        """Remove a cylinder of radius r that starts 5 voxels outside the surface point p and runs ``depth`` into the wall,
        along the inward normal tilted by ``tilt`` degrees.  Its end is rounded (a half sphere of radius r beyond ``depth``)
        unless ``flat``."""
        d = -n
        if tilt:
            k = np.cross(d, np.asarray(tilt_axis, float))
            k = k / (np.linalg.norm(k) + 1e-12)
            c, s_ = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
            d = d * c + np.cross(k, d) * s_ + k * (k @ d) * (1 - c)
        a = p - 5.0 * d
        q = np.stack([z - a[0], y - a[1], x - a[2]], -1)
        t = np.clip(q @ d, 0.0, depth + 5.0)
        dist = np.linalg.norm(q - t[..., None] * d, axis=-1)
        if flat:
            a_ = q @ d
            bone[(dist <= r) & (a_ >= 0.0) & (a_ <= depth + 5.0)] = False
        else:
            bone[dist <= r] = False
        return d

    def add(name, kind, p, diameter, length):
        truth.append({"name": name, "kind": kind, "z": float(p[0]), "y": float(p[1]), "x": float(p[2]), "diameter": float(diameter), "length": float(length)})
    far = wall + 12.0                                                 # through the wall and well into the cavity
    p, n = surface_point(zc + 20, 0); drill(p, n, 3.0, far); add("straight, 6 wide", "tunnel", p, 6, wall)
    p, n = surface_point(zc + 35, 90); drill(p, n, 5.0, far); add("straight, 10 wide", "tunnel", p, 10, wall)
    p, n = surface_point(zc + 25, 180); drill(p, n, 4.0, far / np.cos(np.radians(40)), tilt=40.0); add("oblique 40 deg, 8 wide", "tunnel", p, 8, wall / np.cos(np.radians(40)))
    p, n = surface_point(0, 0, on_cap=0.0); drill(p, n, 4.0, far); add("at the pole of the joint end, 8 wide", "tunnel", p, 8, wall)
    p, n = surface_point(0, 200, on_cap=45.0); drill(p, n, 3.5, far); add("on the round end, 7 wide", "tunnel", p, 7, wall)
    p, n = surface_point(zc + 45, 270); drill(p, n, 4.0, 0.55 * wall); add("blind channel with a round end, 8 wide", "blind tunnel", p, 8, 0.55 * wall + 4.0)
    p, n = surface_point(zc + 30, 300); drill(p, n, 1.0, far); add("2 wide: below the resolution", "narrow", p, 2, wall)
    p, n = surface_point(zc + 50, 330); drill(p, n, 2.5, 11.0, flat=True); add("blind channel, 5 wide and 11 deep", "blind tunnel", p, 5, 11)
    p, n = surface_point(zc + 15, 70); drill(p, n, 5.0, 4.0, flat=True); add("dimple, 10 wide and 4 deep", "dimple", p, 10, 4)
    # a window: the wall is thinned from inside to 4 voxels, then pierced by a hole 12 wide
    p, n = surface_point(zc + 40, 45)
    q = np.stack([z - (p[0] - (4.0 + 16.0) * n[0]), y - (p[1] - (4.0 + 16.0) * n[1]), x - (p[2] - (4.0 + 16.0) * n[2])], -1)
    bone[np.linalg.norm(q, axis=-1) <= 16.0] = False
    drill(p, n, 6.0, 8.0); add("hole 12 wide in a wall 4 thick", "window", p, 12, 4)
    # a groove on the surface, 6 wide and 6 deep, 40 long: the envelope covers it, but it leads nowhere
    for zz in np.arange(zc + 10, zc + 50, 1.0):
        p, n = surface_point(zz, 135)
        q = np.stack([z - p[0], y - p[1], x - p[2]], -1)
        bone[(np.abs(q @ np.array([1.0, 0, 0])) <= 0.75) & (np.abs(q @ np.array([0.0, -n[2], n[1]])) <= 3.0) & (q @ n >= -6.0)] = False
    p, n = surface_point(zc + 30, 135); add("groove on the surface", "groove", p, 6, 0)
    p, n = surface_point(zc + 80, 20); drill(p, n, 4.0, far); add("tunnel beyond the joint region", "outside", p, 8, wall)
    for i in range(int(extra)):
        p, n = surface_point(zc + 12 + 9 * (i % 4), 225 + 25 * (i // 4) + 12 * (i % 4))
        drill(p, n, 3.5, far); add(f"extra tunnel {i + 1}, 7 wide", "tunnel", p, 7, wall)
    return bone.astype(np.uint8), truth
