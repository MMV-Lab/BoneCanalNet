"""Voxel-based morphometry of the pore compartments.

Symbols (after Dempster et al. 2013; Bouxsein et al. 2010):
  TV total (envelope) volume, BV bone volume, Ma.V macro-void volume (only if
  a macro void is separated), Ti.V = TV - Ma.V tissue volume, Po.V volume of
  the pore network, Cl.V volume of closed pores, Po.S / BS pore and bone
  surface, Po.Dm pore diameter (local thickness of the pore space; "Tb.Sp" in
  trabecular bone), B.Th bone thickness (local thickness of the bone phase;
  "Tb.Th" in trabecular bone), Conn.D connectivity density.
"""
from __future__ import annotations

import logging

import cc3d
import numpy as np
import pandas as pd

from .segment import BONE, MACRO, CANAL, LACUNA, EXCLUDED, EXTERIOR, OTHER

log = logging.getLogger("bonecanalnet")


# ------------------------------------------------------------------ surface area
# 13 discrete directions and their Voronoi weights on the unit sphere
# (Ohser & Muecklich 2000; Lang et al. 2001; Legland et al. 2007, MorphoLibJ)
_DIRS = [((1, 0, 0), 0.04577789), ((0, 1, 0), 0.04577789), ((0, 0, 1), 0.04577789),
         ((1, 1, 0), 0.03698063), ((1, -1, 0), 0.03698063), ((1, 0, 1), 0.03698063), ((1, 0, -1), 0.03698063),
         ((0, 1, 1), 0.03698063), ((0, 1, -1), 0.03698063),
         ((1, 1, 1), 0.03519563), ((1, 1, -1), 0.03519563), ((1, -1, 1), 0.03519563), ((1, -1, -1), 0.03519563)]


def surface_area(mask: np.ndarray, chunk: int = 128, step: int = 1) -> float:
    """Surface area (voxel^2) by the Cauchy-Crofton formula: the boundary is
    probed with lines in 13 directions and S = 4 * sum_d c_d * N_d / |d|, where
    N_d is the number of phase changes along direction d.

    Unlike marching cubes on a binary image (which over-estimates smooth
    surfaces by ~8 % because of voxel staircases) the estimator is unbiased
    for randomly oriented surfaces; it needs no mesh and runs slab-wise.
    ``step`` > 1 evaluates a sub-sampled mask (for large smooth surfaces)."""
    if step > 1:
        return surface_area(mask[::step, ::step, ::step], chunk, 1) * step ** 2
    pos = [np.nonzero(mask.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
    if len(pos[0]) == 0:
        return 0.0
    p = np.pad(mask[tuple(slice(q.min(), q.max() + 1) for q in pos)], 1)
    nz, ny, nx = p.shape
    total = 0.0
    for z0 in range(0, nz - 1, chunk):
        q = p[z0:min(z0 + chunk, nz - 1) + 1]          # one extra layer for dz = 1
        m = q.shape[0] - 1
        for (dz, dy, dx), c in _DIRS:
            ys = (slice(max(dy, 0), ny + min(dy, 0)), slice(max(-dy, 0), ny + min(-dy, 0)))
            xs = (slice(max(dx, 0), nx + min(dx, 0)), slice(max(-dx, 0), nx + min(-dx, 0)))
            a_ = q[0:m, ys[1], xs[1]]
            b_ = q[dz:m + dz, ys[0], xs[0]]
            n = int(np.count_nonzero(a_ != b_))
            total += 4.0 * c * n / np.sqrt(dz * dz + dy * dy + dx * dx)
    return float(total)


# ------------------------------------------------------------------------ topology
def euler_characteristic(mask: np.ndarray, chunk: int = 128) -> int:
    """Euler characteristic of the union of closed voxels (26-connectivity),
    chi = #vertices - #edges + #faces - #cubes, computed slab-wise."""
    pos = [np.nonzero(mask.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
    if len(pos[0]) == 0:
        return 0
    sl = tuple(slice(p.min(), p.max() + 1) for p in pos)
    p = np.pad(mask[sl], 1)
    chi = 0
    for z0 in range(0, p.shape[0] - 1, chunk):
        q = p[z0:min(z0 + chunk, p.shape[0] - 1) + 1]
        a, b = q[:-1], q[1:]
        C = int(a.sum())
        F = int((a | b).sum()) + int((a[:, :-1] | a[:, 1:]).sum()) + int((a[:, :, :-1] | a[:, :, 1:]).sum())
        zy = a[:, :-1] | a[:, 1:] | b[:, :-1] | b[:, 1:]
        zx = a[:, :, :-1] | a[:, :, 1:] | b[:, :, :-1] | b[:, :, 1:]
        yx = a[:, :-1, :-1] | a[:, 1:, :-1] | a[:, :-1, 1:] | a[:, 1:, 1:]
        E = int(zy.sum()) + int(zx.sum()) + int(yx.sum())
        V = int((zy[:, :, :-1] | zy[:, :, 1:]).sum())
        chi += V - E + F - C
    return int(chi)


def betti_numbers(mask: np.ndarray, chunk: int = 128, be=None) -> dict:
    """b0 (components), b1 (independent loops/tunnels), b2 (enclosed cavities)."""
    pos = [np.nonzero(mask.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
    if len(pos[0]) == 0:
        return {"euler": 0, "b0": 0, "b1": 0, "b2": 0}
    sl = tuple(slice(p.min(), p.max() + 1) for p in pos)
    sub = np.pad(mask[sl], 1)

    def count(m, conn):
        if be is None:
            return int(cc3d.connected_components(m, connectivity=conn, return_N=True)[1])
        lab, n = be.label(m, conn)
        be.release(lab)
        return int(n)

    b0 = count(sub, 26)
    b2 = count(~sub, 6) - 1
    del sub
    chi = euler_characteristic(mask, chunk)
    return {"euler": chi, "b0": b0, "b1": int(b0 + b2 - chi), "b2": b2}


def fractal_dimension(mask: np.ndarray) -> float:
    """Box-counting dimension of a binary structure (slope over box sizes 2..64)."""
    pos = [np.nonzero(mask.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
    if len(pos[0]) == 0:
        return np.nan
    sub = mask[tuple(slice(p.min(), p.max() + 1) for p in pos)]
    sizes, counts = [], []
    for k in range(1, 7):
        b = 2 ** k
        if min(sub.shape) < 2 * b:
            break
        shp = [int(np.ceil(s / b)) * b for s in sub.shape]
        q = np.pad(sub, [(0, t - s) for s, t in zip(sub.shape, shp)])
        r = q.reshape(shp[0] // b, b, shp[1] // b, b, shp[2] // b, b).any(axis=(1, 3, 5))
        sizes.append(b); counts.append(int(r.sum()))
    if len(sizes) < 3:
        return np.nan
    return float(-np.polyfit(np.log(sizes), np.log(counts), 1)[0])


# -------------------------------------------------------------------- distributions
def weighted_stats(x, prefix, w=None):
    x = np.asarray(x, float)
    if x.size == 0:
        return {f"{prefix}_mean": np.nan, f"{prefix}_sd": np.nan, f"{prefix}_median": np.nan,
                f"{prefix}_p05": np.nan, f"{prefix}_p95": np.nan, f"{prefix}_max": np.nan}
    if w is None:
        q = np.percentile(x, [5, 50, 95])
        return {f"{prefix}_mean": float(x.mean()), f"{prefix}_sd": float(x.std()), f"{prefix}_median": float(q[1]),
                f"{prefix}_p05": float(q[0]), f"{prefix}_p95": float(q[2]), f"{prefix}_max": float(x.max())}
    w = np.asarray(w, float)
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    q = np.interp([0.05, 0.5, 0.95], cw, x[o])
    m = np.average(x, weights=w)
    return {f"{prefix}_mean": float(m), f"{prefix}_sd": float(np.sqrt(np.average((x - m) ** 2, weights=w))),
            f"{prefix}_median": float(q[1]), f"{prefix}_p05": float(q[0]), f"{prefix}_p95": float(q[2]),
            f"{prefix}_max": float(x.max())}


def histogram_table(values, name, bone, bins=60, weights=None, vmax=None, log=False):
    """Probability density of a quantity.  ``log``: geometric bins (8 per
    octave), which suit size distributions spanning orders of magnitude and
    hide the comb that the discrete distance values (square roots of
    integers) leave in fine linear bins."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return pd.DataFrame()
    if log:
        lo = max(float(values[values > 0].min()), 1e-9) if (values > 0).any() else 1e-9
        hi = float(values.max())
        e = 2.0 ** np.arange(np.floor(np.log2(lo) * 8) / 8, np.log2(max(hi, lo * 1.01)) + 0.126, 0.125)
        h, e = np.histogram(values, bins=e, weights=weights, density=True)
    else:
        vmax = vmax or float(np.percentile(values, 99.9))
        h, e = np.histogram(values, bins=bins, range=(0, max(vmax, 1e-9)), weights=weights, density=True)
    return pd.DataFrame({"bone": bone, "quantity": name, "bin_lo": e[:-1], "bin_hi": e[1:], "density": h})


# --------------------------------------------------------------------------- main
def _sample_mask(mask, k):
    """Every k-th lattice voxel of a mask (for distribution statistics)."""
    if k <= 1:
        return mask
    out = np.zeros(mask.shape, bool)
    out[::k, ::k, ::k] = mask[::k, ::k, ::k]
    return out


def measure(comp, lt, frame, roi, cfg, be, tab, dp_c, s_c):
    """Global morphometric descriptors of one bone.

    ``comp`` label volume, ``lt`` sparse local-thickness radii of the pore
    network, ``dp_c`` coarse map (stride ``s_c``) of the distance to the outer
    surface.  Returns (dict, histogram table, profile table)."""
    vs = cfg.voxel_size
    v3, v2 = vs ** 3, vs ** 2
    n = {k: int(np.count_nonzero(comp == k)) for k in (BONE, MACRO, CANAL, LACUNA, EXCLUDED)}
    TV = sum(n.values())
    TiV = TV - n[MACRO]
    m = {
        "TV": TV * v3, "BV": n[BONE] * v3, "Ma.V": n[MACRO] * v3, "Ti.V": TiV * v3,
        "Po.V": n[CANAL] * v3, "Cl.V": n[LACUNA] * v3, "excluded_void_V": n[EXCLUDED] * v3,
        "BV/TV": n[BONE] / max(TV, 1), "Ma.V/TV": n[MACRO] / max(TV, 1),
        "Po.V/Ti.V": n[CANAL] / max(TiV, 1), "Cl.V/Ti.V": n[LACUNA] / max(TiV, 1),
        "Ti.Po": (n[CANAL] + n[LACUNA]) / max(TiV, 1),
        "Po.tot": (n[CANAL] + n[LACUNA] + n[MACRO]) / max(TV, 1),
    }
    hists = []
    extra = {}
    # ---- surfaces (Cauchy-Crofton)
    canal = comp == CANAL
    ps = surface_area(canal, cfg.chunk, cfg.surface_step)
    m["Po.S"] = ps * v2
    m["Po.S/Po.V"] = ps / max(n[CANAL], 1) / vs
    bone = comp == BONE
    bs = surface_area(bone, cfg.chunk, cfg.surface_step)
    m["BS"] = bs * v2
    m["BS/BV"] = bs / max(n[BONE], 1) / vs
    step = 2 if TV > 2e7 else 1
    inside = (comp != EXTERIOR) & (comp != OTHER)
    m["Ps.S"] = surface_area(inside, cfg.chunk, step) * v2          # outer (periosteal) envelope surface
    del inside
    m["Ec.S"] = surface_area(comp == MACRO, cfg.chunk, step) * v2 if n[MACRO] else 0.0
    # ---- pore diameter: local thickness of the pore space (volume-weighted)
    if n[CANAL]:
        d = 2.0 * np.maximum(lt.val - cfg.edt_bias, 0.5) * vs
        m.update(weighted_stats(d, "Po.Dm"))
        q = np.percentile(d, [25, 75])
        m["Po.Dm_p25"], m["Po.Dm_p75"] = float(q[0]), float(q[1])
        hists.append(histogram_table(d[::max(1, len(d) // 5_000_000)], "pore_diameter_volume_weighted", roi.name, log=True))
        try:  # PoreSpy pore-size distribution of the same values (cross-check)
            import porespy as ps_
            psd = ps_.metrics.pore_size_distribution(lt.val[::max(1, len(d) // 2_000_000)], bins=25, log=False,
                                                     voxel_size=vs)
            m["psd_porespy_mode_radius"] = float(psd.bin_centers[np.argmax(psd.pdf)])
        except Exception as e:  # pragma: no cover
            log.debug("porespy PSD skipped: %s", e)
        del d
    # ---- bone thickness: local thickness of the bone phase ("Tb.Th" where trabecular)
    if n[BONE]:
        bt = 2.0 * be.local_thickness_sparse(bone, cap=cfg.vox(cfg.thickness_cap)) * vs
        st = weighted_stats(bt, "B.Th")
        m.update(st)
        hists.append(histogram_table(bt[::max(1, len(bt) // 5_000_000)], "bone_thickness_volume_weighted", roi.name, log=True))
        # sample on a lattice, with positions, for the regional maps
        k_ = int(max(1, np.ceil((TiV / 4e6) ** (1 / 3))))
        sub = np.zeros(comp.shape, bool)
        sub[::k_, ::k_, ::k_] = True
        sub &= bone
        extra["bone_thickness_sample"] = (np.argwhere(sub).astype(np.int32), bt[sub[bone]].astype(np.float32))
        del bt, sub
    # ---- distances from bone tissue to the pore network / to any free space
    cap = cfg.vox(cfg.distance_cap)
    if n[CANAL] and n[BONE]:
        at = _sample_mask(bone, int(max(1, round((n[BONE] / 3e6) ** (1 / 3)))))
        dc = be.capped_edt_sparse(~canal, at, cap) * vs
        st = weighted_stats(dc, "dist_to_pore")
        m.update({k: st[k] for k in ("dist_to_pore_mean", "dist_to_pore_median", "dist_to_pore_p95", "dist_to_pore_max")})
        hists.append(histogram_table(dc, "bone_to_pore_distance", roi.name))
        ds = be.capped_edt_sparse((comp == BONE) | (comp == OTHER), at, cap) * vs
        st = weighted_stats(ds, "dist_to_supply")
        m.update({k: st[k] for k in ("dist_to_supply_mean", "dist_to_supply_median", "dist_to_supply_p95",
                                     "dist_to_supply_max")})
        hists.append(histogram_table(ds, "bone_to_free_space_distance", roi.name))
        m["distance_cap_reached"] = bool(max(dc.max(), ds.max()) >= cap * vs - 1e-6)
        del at, dc, ds
    # ---- topology of the pore space and of the bone
    bt_ = betti_numbers(canal, cfg.chunk, be)
    m.update({"Po.euler": bt_["euler"], "Po.b0": bt_["b0"], "Po.b1": bt_["b1"], "Po.b2": bt_["b2"],
              "Conn.D": bt_["b1"] / max(TiV * v3, 1e-12)})
    m["Po.fractal_dim"] = fractal_dimension(canal)
    del canal
    if cfg.bone_topology and n[BONE]:
        bb = betti_numbers(bone, cfg.chunk, be)
        m.update({"B.b0": bb["b0"], "B.b1": bb["b1"], "B.b2": bb["b2"],
                  "B.Conn.D": bb["b1"] / max(TV * v3, 1e-12)})
    del bone
    # ---- closed pores
    cl = tab[tab["class"] == "closed"] if len(tab) else tab
    m["N.Cl"] = int(len(cl))
    m["N.Cl/BV"] = len(cl) / max(n[BONE] * v3, 1e-12)
    if len(cl):
        m["Cl.V_mean"] = float(cl.volume.mean()); m["Cl.V_median"] = float(cl.volume.median())
        m["Cl.elongation_mean"] = float(cl.elongation.mean())
    # ---- spatial profiles (axial / radial / angular sector) on a voxel lattice
    st_ = int(max(1, np.ceil((TiV / 1.5e6) ** (1 / 3))))
    lat = comp[::st_, ::st_, ::st_]
    tissue = (lat != EXTERIOR) & (lat != OTHER) & (lat != MACRO)
    pos = np.argwhere(tissue) * st_
    off = np.array([s_.start for s_ in roi.bbox])
    s_norm, _, _, _, ang, rad = frame.local(pos + off)
    lab = lat[tissue]
    c = np.minimum(pos // s_c, np.array(dp_c.shape) - 1)
    dp = dp_c[c[:, 0], c[:, 1], c[:, 2]]
    radial = rad / (rad + dp + 1e-9)
    prof = []
    for name, val, nb, rng in (("axial", s_norm, cfg.n_axial_bins, (0, 1)),
                               ("radial", radial, cfg.n_depth_bins, (0, 1)),
                               ("sector", ang, cfg.n_sectors, (0, 360))):
        e = np.linspace(*rng, nb + 1)
        b = np.clip(np.digitize(val, e) - 1, 0, nb - 1)
        tot = np.bincount(b, minlength=nb).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            prof.append(pd.DataFrame({
                "bone": roi.name, "profile": name, "bin_lo": e[:-1], "bin_hi": e[1:],
                "tissue_volume": tot * st_ ** 3 * v3,
                "pore_fraction": np.bincount(b, weights=(lab == CANAL), minlength=nb) / tot,
                "closed_fraction": np.bincount(b, weights=(lab == LACUNA), minlength=nb) / tot,
                "bone_fraction": np.bincount(b, weights=(lab == BONE), minlength=nb) / tot}))
    prof = pd.concat(prof, ignore_index=True) if prof else pd.DataFrame()
    hist = pd.concat([h for h in hists if len(h)], ignore_index=True) if hists else pd.DataFrame()
    return m, hist, prof, extra
