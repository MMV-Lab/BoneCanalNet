"""End-to-end analysis of one specimen (one binary TIFF volume)."""
from __future__ import annotations

import gc
import os
import json
import logging
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from . import ANALYSIS_VERSION, __version__, ctseg as CT, morphometry as M, network as NW, regions as RG, segment as S, skeleton as K
from .backend import Backend
from .config import Config
from .io import binarize, load_volume, save_tiff
from .orientation import BoneFrame, orientation_tensor

log = logging.getLogger("bonecanalnet")

EXTENSIVE = ["TV", "BV", "Ma.V", "Ti.V", "Po.V", "Cl.V", "excluded_void_V", "Po.S", "BS", "Ps.S", "Ec.S", "N.Cl",
             "Po.b0", "Po.b1", "Po.b2", "Po.euler", "B.b0", "B.b1", "B.b2", "N.branches", "N.nodes", "N.junctions",
             "N.ends_blind", "N.openings_periosteal", "N.openings_endosteal", "N.network_components", "N.loops",
             "Po.Le_total", "N.branches_isolated", "N.branches_terminal", "N.branches_link", "N.branches_cycle",
             "N.transcortical_components", "N.closed_components", "N.transcortical_paths",
             "N.mouths_periosteal", "N.mouths_endosteal", "mouth_area_periosteal", "mouth_area_endosteal",
             "hydraulic_conductance", "snow_N.pores", "snow_N.throats"]


BIG_TABLES = ("branches", "nodes", "snow_pores", "snow_throats")


class _WarningCollector(logging.Handler):
    """Keeps the warnings of a run so they can be shown in the report."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _memory():
    """(current, peak) resident memory of this process in GB, on any platform.
    Values are NaN where the operating system does not report them."""
    cur = peak = float("nan")
    try:                                   # Windows, Linux, macOS
        import psutil
        mi = psutil.Process().memory_info()
        cur = mi.rss / 1024 ** 3
        if hasattr(mi, "peak_wset"):       # Windows reports the peak directly
            peak = mi.peak_wset / 1024 ** 3
    except Exception:
        pass
    try:                                   # Unix only: the module does not exist on Windows
        import resource
        if cur != cur:
            try:
                with open("/proc/self/statm") as f:
                    cur = int(f.read().split()[1]) * resource.getpagesize() / 1024 ** 3
            except Exception:
                pass
        if peak != peak:
            mx = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss      # kB on Linux, bytes on macOS
            peak = mx / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)
    except Exception:
        pass
    return cur, peak


def _current_rss() -> float:
    return _memory()[0]


def _anon_rss():
    """Resident memory that is not backed by files (Linux only, else None).
    The total resident size also counts memory-mapped input and scratch
    files, which the operating system can drop at any time."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) / 1024 ** 2
    except Exception:
        pass
    return None


def release_memory():
    """Return freed heap memory to the operating system.  The multi-threaded
    C/C++ kernels (EDT, labelling) leave freed blocks in per-thread malloc
    arenas; without trimming, the resident size creeps up from bone to bone."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:       # non-glibc platforms (Windows, macOS): nothing to do
        pass


class Timer:
    def __init__(self):
        self.rows = []
        self._peak = 0.0

    @contextmanager
    def __call__(self, stage, bone="-"):
        t = time.perf_counter()
        yield
        dt = time.perf_counter() - t
        cur, rss = _memory()
        if cur == cur:                      # keep a running maximum where no OS peak is available
            self._peak = max(self._peak, cur)
        if rss != rss:
            rss = self._peak
        known = cur == cur
        anon = _anon_rss()
        self.rows.append({"bone": bone, "stage": stage, "seconds": round(dt, 2),
                          "rss_gb": round(cur, 2) if known else None,
                          "rss_anon_gb": round(anon, 2) if anon is not None else None,
                          "peak_rss_gb": round(rss, 2) if (known or rss > 0) else None})
        mem = f"RSS {cur:.2f} GB, peak {rss:.2f} GB" if known else "memory use not available: pip install psutil"
        log.info("[%s] %-28s %7.1f s   (%s)", bone, stage, dt, mem)


def _downsample(vol, k, bone_value):
    from .segment import _coarse_fraction
    return _coarse_fraction(vol, k, bone_value) >= 0.5


def branch_summary(br: pd.DataFrame, pts: dict, frame: BoneFrame | None) -> dict:
    """Skeleton-based descriptors of one bone (or of pooled bones)."""
    m = {}
    if len(br) == 0:
        return m
    w = br.length.values
    m["Po.Dm_skel_mean"] = float(np.average(br.diameter, weights=w))       # length-weighted
    m["Po.Dm_skel_median"] = float(br.diameter.median())
    m["Po.Dm_skel_sd"] = float(np.sqrt(np.average((br.diameter - m["Po.Dm_skel_mean"]) ** 2, weights=w)))
    m["Po.Le_mean"] = float(br.length.mean())
    m["Po.Le_median"] = float(br.length.median())
    t = br.tortuosity.dropna()
    m["tortuosity_mean"] = float(np.average(t, weights=br.length[t.index])) if len(t) else np.nan
    m["tortuosity_median"] = float(t.median()) if len(t) else np.nan
    m["tortuosity_p90"] = float(t.quantile(0.9)) if len(t) else np.nan
    m["radius_cv_mean"] = float(np.average(br.radius_cv, weights=w))
    m["aspect_ratio_median"] = float(br.aspect_ratio.median())
    m["radial_pos_mean"] = float(np.average(br.radial_pos, weights=w))
    m["rel_depth_mean"] = float(np.average(br.rel_depth.fillna(0.5), weights=w)) if br.rel_depth.notna().any() else np.nan
    for c in ("longitudinal", "radial", "circumferential", "oblique"):
        m[f"orient_frac_{c}"] = float((br[f"frac_{c}"] * w).sum() / w.sum())
    tr = m["orient_frac_radial"] + m["orient_frac_circumferential"]
    m["laminarity_index"] = float(m["orient_frac_circumferential"] / tr) if tr > 0 else np.nan
    m["phi_mean"] = float(np.average(br.phi, weights=w))
    vec = br[["dir_z", "dir_y", "dir_x"]].values
    ev, evec, da, fa = orientation_tensor(vec, w)
    m["orient_DA"], m["orient_FA"] = da, fa
    m["orient_ev1"], m["orient_ev2"], m["orient_ev3"] = map(float, ev)
    if frame is not None:
        m["orient_principal_phi"] = float(np.degrees(np.arccos(min(abs(float(evec[:, 0] @ frame.e1)), 1.0))))
    return m


def network_profiles(prof: pd.DataFrame, pts: dict, cfg: Config) -> pd.DataFrame:
    """Add skeleton-based columns to the spatial profiles: network length and
    length density, length-weighted pore diameter and the longitudinal share
    of the network, per axial / radial / angular bin."""
    if not len(prof) or not pts:
        return prof
    prof = prof.copy()
    for col in ("network_length", "length_density", "pore_diameter_skel", "frac_longitudinal"):
        prof[col] = np.nan
    key = {"axial": "axial_pos", "radial": "radial_pos", "sector": "sector_angle"}
    dl, d = pts["dl"].astype(float), 2.0 * pts["radius"].astype(float)
    lon = (pts["cls"] == "longitudinal") * dl
    for name, col in key.items():
        m = prof.profile == name
        if not m.any():
            continue
        e = np.r_[prof.loc[m, "bin_lo"].values, prof.loc[m, "bin_hi"].values[-1]]
        v = pts[col].astype(float)
        ok = np.isfinite(v)
        b = np.clip(np.digitize(v[ok], e) - 1, 0, len(e) - 2)
        L = np.bincount(b, weights=dl[ok], minlength=len(e) - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            prof.loc[m, "network_length"] = L
            prof.loc[m, "length_density"] = L / prof.loc[m, "tissue_volume"].values
            prof.loc[m, "pore_diameter_skel"] = np.bincount(b, weights=(d * dl)[ok], minlength=len(e) - 1) / L
            prof.loc[m, "frac_longitudinal"] = np.bincount(b, weights=lon[ok], minlength=len(e) - 1) / L
    return prof


def _qc_slices(comp, frame, roi):
    """Three transverse sections and one longitudinal section of the label volume."""
    ax_long = int(np.argmax(np.abs(frame.e1)))
    other = [a for a in range(3) if a != ax_long]
    occ = np.nonzero((comp == S.BONE).any(axis=tuple(other)))[0]
    out = []
    if len(occ) == 0:
        return out
    for z in np.percentile(occ, [15, 50, 85]).astype(int):
        sl = np.take(comp, z, axis=ax_long)
        ys, xs = np.nonzero(sl == S.BONE)
        if len(ys) == 0:
            continue
        crop = sl[max(ys.min() - 8, 0):ys.max() + 9, max(xs.min() - 8, 0):xs.max() + 9]
        out.append({"title": f"transverse section, axis {ax_long} = {int(z) + roi.bbox[ax_long].start}",
                    "image": np.ascontiguousarray(crop), "kind": "transverse"})
    cy = np.nonzero((comp == S.BONE).any(axis=tuple(a for a in range(3) if a != other[0])))[0]
    y = int(np.median(cy)) if len(cy) else comp.shape[other[0]] // 2
    sec = np.take(comp, y, axis=other[0])
    if sec.shape[0] > sec.shape[1]:
        sec = sec.T
    ys, xs = np.nonzero(sec == S.BONE)
    if len(ys):
        sec = sec[max(ys.min() - 8, 0):ys.max() + 9, max(xs.min() - 8, 0):xs.max() + 9]
    out.append({"title": "longitudinal section", "image": np.ascontiguousarray(sec), "kind": "longitudinal"})
    return out


SCOPE_NOTE = "Scope of this analysis: the joint tunnels only (<code>analysis: joint_tunnels</code>). The pore space and the network of this analysis are the entries of the channels that enter the bone through its surface in the joint region, as the tunnel analysis delimits them (METHODS, section 9). All other pore space of the bone is treated as the cavity these tunnels lead to: it appears as “macro void”, and closed pores are left out. Every descriptor of pores, network and regions therefore describes the tunnel entries, not the pore system of the whole bone; descriptors of the bone itself (volume, thickness) are unchanged."


def restrict_to_joint_tunnels(comp, roi, frame, surf, cfg: Config, be: Backend):
    """``analysis: joint_tunnels``: make the entries of the joint tunnels the pore space of the analysis (``comp`` is changed in place).

    The tunnels are found by ``tunnels.analyse_bone`` on the classified pore space, exactly as the tunnel analysis does
    afterwards from the saved labels.  Pore-network voxels outside the entries become ``MACRO`` (the space the tunnels
    lead to: a tunnel then has a mouth at either end, as a canal between the outer surface and the marrow cavity has
    in the mode with a macro void); closed pores become ``EXCLUDED``.  The local thickness is computed again for the
    entries alone, so that no sphere centred in the cavity behind a tunnel widens it.
    Returns (local thickness, component table, info)."""
    import cc3d
    from . import tunnels as TU
    st_ = TU.settings_from(cfg)
    box = np.array([[x.start, x.stop] for x in roi.bbox], int)
    bone = {"name": roi.name, "bbox": box, "frame": json.loads(json.dumps(frame.to_dict(), default=_json)), "surface": surf, "points": None, "comp": comp}
    table, _, block = TU.analyse_bone({"voxel": float(cfg.voxel_size), "cfg": cfg, "unit": cfg.unit, "specimen": ""}, bone, st_)
    keep = np.zeros(comp.shape, bool)
    n_ent = 0
    if block is not None and len(block["vox"]):
        use = np.ones(len(block["id"]), bool) if cfg.tunnel_network_windows else ~block["window"]
        v = block["vox"][use] - box[:, 0]
        keep[v[:, 0], v[:, 1], v[:, 2]] = True
        n_ent = int(len(np.unique(block["id"][use])))
    canal = comp == S.CANAL
    if (keep & ~canal).any():
        raise RuntimeError(f"{roi.name}: a tunnel entry lies outside the pore network")
    n_before = int(canal.sum())
    comp[canal & ~keep] = S.MACRO
    comp[comp == S.LACUNA] = S.EXCLUDED
    del canal
    vs = cfg.voxel_size
    cols = ["bone", "component", "class", "volume", "z", "y", "x", "extent_z", "extent_y", "extent_x", "touches_macro", "touches_exterior", "equiv_diameter",
            "semi_a", "semi_b", "semi_c", "elongation", "flatness"]
    if keep.any():
        free = (comp != S.BONE) & (comp != S.OTHER)
        lt = S.SparseMap(S.flat_index(keep), be.local_thickness_sparse(keep, free=free, cap=cfg.vox(cfg.thickness_cap)), comp.shape)
        del free
        labels, n = be.label(keep, 26)
        stt = cc3d.statistics(labels)
        ids = np.arange(1, n + 1)
        t_m = np.zeros(n + 1, bool); t_e = np.zeros(n + 1, bool)
        t_m[S._touching(labels, keep, comp == S.MACRO)] = True
        t_e[S._touching(labels, keep, comp == S.EXTERIOR)] = True
        be.release(labels)
        del labels
        cen = np.asarray(stt["centroids"], float)[ids]
        ext = np.array([[x.stop - x.start for x in stt["bounding_boxes"][k]] for k in ids], float).reshape(-1, 3)
        tab = pd.DataFrame({"bone": roi.name, "component": ids, "class": "network", "volume": stt["voxel_counts"][ids].astype(np.int64) * vs ** 3,
                            "z": (cen[:, 0] + box[0, 0]) * vs, "y": (cen[:, 1] + box[1, 0]) * vs, "x": (cen[:, 2] + box[2, 0]) * vs,
                            "extent_z": ext[:, 0] * vs, "extent_y": ext[:, 1] * vs, "extent_x": ext[:, 2] * vs,
                            "touches_macro": t_m[ids], "touches_exterior": t_e[ids]})
        tab["equiv_diameter"] = (6 * tab.volume / np.pi) ** (1 / 3)
        for col in ("semi_a", "semi_b", "semi_c", "elongation", "flatness"):
            tab[col] = np.nan
    else:
        lt = S.SparseMap(np.zeros(0, np.uint32), np.zeros(0, np.float32), comp.shape)
        tab = pd.DataFrame(columns=cols)
    info = {"entries": n_ent, "entry_voxels": int(keep.sum()), "pore_network_voxels_before": n_before, "windows_included": bool(cfg.tunnel_network_windows),
            "blind_included": bool(st_["include_blind"]), "openings_examined": int(len(table))}
    log.info("%s: analysis restricted to the joint tunnels - %d entries, %d of %d pore-network voxels (%.2f %%)", roi.name, n_ent, info["entry_voxels"], n_before,
             100.0 * info["entry_voxels"] / max(n_before, 1))
    return lt, tab, info


def analyze_bone(vol, roi, nearest, c, cfg: Config, be: Backend, timer: Timer, out: Path, ref=None, aux=None, anatomy=None, parts=None):
    """Full analysis of one bone.  Returns a dict of result tables.

    ``ref``: optional reference pore segmentation (same shape as ``vol``).  If
    given, it replaces the pore space derived from the bone mask - used only
    to validate the pipeline against a manual / independent segmentation."""
    b = roi.name
    vs = cfg.voxel_size
    off = np.array([s.start for s in roi.bbox])
    with timer("bone labels", b):
        comp, n_speck = S.init_labels(vol, roi, nearest, c, cfg, be, parts)
    env, growth = {"lids": []}, None
    if ref is None:
        with timer("tissue envelope", b):
            wall = None
            if aux is not None and aux.get("wall") is not None:
                wall = S.upsample_labels(aux["wall"].view(np.uint8), int(aux["stride"]), roi.bbox, comp.shape).astype(bool)
                if not wall.any():
                    wall = None
            env = S.tissue_envelope(comp, roi, cfg, be, wall)
            if env["scan_edge_closed"]:
                log.info("%s: cut by the edge of the scanned region - closed there", b)
            if env["open_end_sealed"]:
                log.info("%s: open end (exposed marrow cavity) sealed by filling the cross-sections along axis %d "
                         "(+%.0f %% enclosed void)", b, env["slice_fill_axis"], 100 * env["slice_fill_gain"])
            growth = S.envelope_stability(comp, cfg.vox(cfg.closing_radius), be, wall=wall, fill_axis=env["slice_fill_axis"],
                                          lids=env["lids"])
            del wall
            if growth > 0.03:
                log.warning("%s: the enclosed void grows by %.0f %% when the closing radius is increased by "
                            "half. The envelope is probably leaking through an opening wider than "
                            "`closing_radius` - check the QC figure and increase it.", b, 100 * growth)
    else:
        with timer("reference pores", b):
            r_ = binarize(np.asarray(ref[roi.bbox]), None)
            r_ &= S.upsample_labels(nearest, c, roi.bbox, comp.shape) == roi.index
            r_ &= comp == S.EXTERIOR
            comp[r_] = S.VOID
            del r_
    release_memory()
    with timer("pore classification + local thickness", b):
        lt, tab, pinfo = S.classify_pores(comp, roi, cfg, be)
    release_memory()
    with timer("reference frame + depth maps", b):
        s_c = int(max(2, np.ceil((comp.size / 3e7) ** (1 / 3))))
        lat = comp[::s_c, ::s_c, ::s_c]
        inside_c = (lat != S.EXTERIOR) & (lat != S.OTHER)
        dp_c = be.edt(inside_c) * np.float32(s_c)
        macro_c = lat == S.MACRO
        de_c = be.edt(~macro_c) * np.float32(s_c) if macro_c.any() else None
        frame = BoneFrame(inside_c, off, seed=cfg.seed, scale=s_c)
        frame.orient(**(anatomy or {}), joint_end=cfg.joint_end)
        del lat, inside_c, macro_c
        if frame.elongation < 1.5:
            log.warning("%s: the bone piece is not elongated (%.2f) - long axis / orientation "
                        "angles are poorly defined", b, frame.elongation)

    def depth_at(coords):
        cc = np.minimum(np.asarray(coords).astype(np.int64) // s_c, np.array(dp_c.shape) - 1)
        dp = dp_c[cc[:, 0], cc[:, 1], cc[:, 2]]
        de = de_c[cc[:, 0], cc[:, 1], cc[:, 2]] if de_c is not None else np.full(len(cc), np.nan, np.float32)
        return dp, de

    mode = str(getattr(cfg, "analysis", "full")).lower()
    full = mode != "tunnels"
    surf0 = jt_info = None
    if mode == "joint_tunnels":
        # the same analysis, on the joint tunnels only: find them now, and make their entries the pore space of all that follows
        k_v0 = int(max(1, np.ceil(max(comp.shape) / 220)))
        coarse0 = np.ascontiguousarray(comp[::k_v0, ::k_v0, ::k_v0])
        surf0 = RG.surface(coarse0, k_v0, frame, roi, cfg)
        with timer("write labels", b):                    # the classification of the whole pore space, which the tunnel analysis reads
            save_tiff(out / "labels" / f"{b}_compartments_whole_pore_space.tif", comp, vs, cfg.unit)
        with timer("joint tunnels: pore space of the analysis", b):
            lt, tab, jt_info = restrict_to_joint_tunnels(comp, roi, frame, surf0, cfg, be)
            pinfo["macro_threshold_info"] = {"method": "joint tunnels only: all pore space outside the tunnel entries"}
            lat = comp[::s_c, ::s_c, ::s_c]                # depth below the space the tunnels lead to
            macro_c = lat == S.MACRO
            de_c = be.edt(~macro_c) * np.float32(s_c) if macro_c.any() else None
            del lat, macro_c
        release_memory()
    if full:
        with timer("morphometry", b):
            m, hist, prof, extra = M.measure(comp, lt, frame, roi, cfg, be, tab, dp_c, s_c)
        release_memory()
        if mode != "joint_tunnels" and (m["Po.V"] + m["Ma.V"]) / max(m["TV"], 1e-12) < 0.005:
            log.warning("%s: almost no internal pore space found (%.2f %% of the envelope). If this bone has "
                        "a pore system, the envelope probably leaked through an opening wider than "
                        "`closing_radius` - increase it.", b, 100 * (m["Po.V"] + m["Ma.V"]) / max(m["TV"], 1e-12))
        with timer("mouths + thinning", b):
            mouths, mouth_vox, mouth_side, whiskers = K.find_mouths(comp, roi, cfg, be)
            sk_coords = K.thin(comp, cfg, be, whiskers)
        release_memory()
        with timer("skeleton graph (skan)", b):
            sk, br, nd, pts, sinfo = K.build(sk_coords, comp.shape, lt.at, depth_at, frame, roi, cfg, mouth_vox, mouth_side)
            del sk
        if len(mouths):
            for side in ("periosteal", "endosteal"):
                mm = mouths[mouths.side == side]
                m[f"N.mouths_{side}"] = int(len(mm))
                m[f"mouth_area_{side}"] = float(mm.area_vox.sum() * vs ** 2)
            m["surface_porosity_periosteal"] = m.get("mouth_area_periosteal", 0.0) / max(m["Ps.S"], 1e-12)
        paths = ctab = pd.DataFrame()
        if len(br):
            prof = network_profiles(prof, pts, cfg)
            with timer("network analysis", b):
                gm, ctab, paths = NW.graph_metrics(br, nd, m["Ti.V"], m["Ps.S"], m["Ec.S"], m.get("B.Th_mean"), cfg)
                m.update(gm)
                m.update(branch_summary(br, pts, frame))
                m["Po.Dm_equiv"] = 2 * float(np.sqrt(m["Po.V"] / np.pi / max(m["Po.Le_total"], 1e-9)))
        with timer("regional maps", b):
            reg = RG.measure(comp, lt, frame, roi, cfg, dp_c, s_c, extra.get("bone_thickness_sample"), pts, nd)
        pores = throats = pd.DataFrame()
        release_memory()
        if cfg.snow and m["Po.V"] > 0:
            with timer("pore network (PoreSpy SNOW2)", b):
                try:
                    sm, pores, throats, _ = NW.snow_network(comp == S.CANAL, roi, cfg)
                    m.update(sm)
                except Exception as e:  # SNOW is auxiliary: never abort the run
                    log.warning("SNOW2 failed for %s: %s", b, str(e)[:200])
            release_memory()
    else:
        # "tunnels" mode: the joint-tunnel analysis needs the bone, its envelope, the classified pore space, the frame and the
        # surface - all computed above and below exactly as in the full analysis.  Morphometry, centre-line, network,
        # regional maps and SNOW are left out.
        m, sinfo, pts = {}, {}, {}
        hist = prof = mouths = br = nd = reg = pores = throats = paths = ctab = pd.DataFrame()
        sk_coords = np.empty((0, 3), np.int64)
    # ---- QC / provenance
    qc = {"bone": b, "index": roi.index, "bbox": [[s.start, s.stop] for s in roi.bbox],
          "bone_speck_voxels_removed": n_speck, "virtual_lids": env["lids"], "envelope_growth": growth, "pieces": roi.parts,
          "scan_edge_closed": env.get("scan_edge_closed", False), "open_end_sealed": env.get("open_end_sealed", False),
          "slice_fill_gain": env.get("slice_fill_gain", 0.0),
          "frame": frame.to_dict(), **pinfo, **sinfo}
    if jt_info is not None:
        qc["joint_tunnels"] = jt_info
    m = {"bone": b, **m, "macro_threshold": pinfo["macro_threshold_vox"] * vs,
         "bone_elongation": frame.elongation, "bone_length": (frame.s_max - frame.s_min) * vs}
    slices = _qc_slices(comp, frame, roi)
    k_v = int(max(1, np.ceil(max(comp.shape) / 220)))
    comp_coarse = np.ascontiguousarray(comp[::k_v, ::k_v, ::k_v])
    surf = surf0 if surf0 is not None else RG.surface(comp_coarse, k_v, frame, roi, cfg)
    if cfg.save_labels or not full:                     # the tunnel analysis reads the compartment labels
        with timer("write labels", b):
            # joint_tunnels: these are the labels the analysis used (tunnel entries = 3, all other pore space = 2)
            save_tiff(out / "labels" / (f"{b}_compartments.tif" if mode != "joint_tunnels" else f"{b}_compartments_joint_tunnels.tif"), comp, vs, cfg.unit)
            if len(sk_coords):
                skel = np.zeros(comp.shape, np.uint8)
                skel[sk_coords[:, 0], sk_coords[:, 1], sk_coords[:, 2]] = 1
                save_tiff(out / "labels" / f"{b}_skeleton.tif", skel, vs, cfg.unit)
                del skel
            if cfg.save_thickness_map:
                save_tiff(out / "labels" / f"{b}_pore_diameter.tif", (2 * lt.dense() * vs).astype(np.float32), vs, cfg.unit)
    del comp
    return dict(metrics=m, branches=br, nodes=nd, pore_components=tab, network_components=ctab,
                transcortical_paths=paths, mouths=mouths, profiles=prof, distributions=hist, snow_pores=pores,
                regions=reg, surface=surf,
                snow_throats=throats, qc=qc, points=pts, frame=frame, roi=roi, qc_slices=slices,
                comp_coarse=comp_coarse, coarse_stride=k_v)


def pooled_metrics(rows: list[dict], br_all: pd.DataFrame) -> dict:
    """Specimen-level row: extensive quantities are summed, ratios recomputed."""
    df = pd.DataFrame(rows)
    p = {"bone": "all"}
    for k in EXTENSIVE:
        if k in df:
            p[k] = float(df[k].sum())
    safe = lambda a, b: p[a] / p[b] if p.get(b) else np.nan
    p.update({"BV/TV": safe("BV", "TV"), "Ma.V/TV": safe("Ma.V", "TV"), "Po.V/Ti.V": safe("Po.V", "Ti.V"),
              "Cl.V/Ti.V": safe("Cl.V", "Ti.V"), "Ti.Po": (p["Po.V"] + p["Cl.V"]) / p["Ti.V"],
              "Po.tot": (p["Po.V"] + p["Cl.V"] + p["Ma.V"]) / p["TV"],
              "Po.S/Po.V": safe("Po.S", "Po.V"), "BS/BV": safe("BS", "BV"), "Conn.D": safe("Po.b1", "Ti.V"),
              "N.Cl/BV": safe("N.Cl", "BV")})
    if "B.b1" in p:
        p["B.Conn.D"] = safe("B.b1", "TV")
    if "Po.Le_total" in p and p.get("Ti.V"):
        p.update({"Po.Le_density": safe("Po.Le_total", "Ti.V"), "N.branches/Ti.V": safe("N.branches", "Ti.V"),
                  "N.junctions/Ti.V": safe("N.junctions", "Ti.V"), "Conn.D_graph": safe("N.loops", "Ti.V"),
                  "openings_periosteal_per_area": safe("N.openings_periosteal", "Ps.S"),
                  "openings_endosteal_per_area": safe("N.openings_endosteal", "Ec.S"),
                  "loops_per_junction": safe("N.loops", "N.junctions")})
        p["Po.Dm_equiv"] = 2 * float(np.sqrt(p["Po.V"] / np.pi / max(p["Po.Le_total"], 1e-9)))
    for k, wkey in (("Po.Dm_mean", "Po.V"), ("B.Th_mean", "BV"), ("dist_to_pore_mean", "BV"),
                    ("dist_to_supply_mean", "BV")):
        if k in df and wkey in df and df[wkey].sum() > 0:
            p[k] = float(np.average(df[k].fillna(0), weights=df[wkey]))
    if len(br_all):
        p.update(branch_summary(br_all, None, None))
    return p


def run(volume_path, out_dir, cfg: Config | None = None, specimen: str | None = None, pore_reference=None,
        **overrides):
    """Analyse one volume.  Returns the summary DataFrame (one row per bone + 'all').

    ``pore_reference``: path of a pore segmentation to analyse *instead of*
    the pore space derived from the bone mask (validation only, see
    :mod:`bonecanalnet.evaluate`)."""
    cfg = cfg or Config()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    mode = str(getattr(cfg, "analysis", "full")).lower()
    if mode not in ("full", "tunnels", "joint_tunnels"):
        raise ValueError(f"analysis: '{cfg.analysis}' - use 'full', 'joint_tunnels' or 'tunnels'")
    full = mode != "tunnels"                                # 'joint_tunnels' is the full analysis, on the tunnel entries
    if mode != "full":
        from . import tunnels as TU
        TU.settings_from(cfg)                               # stops here, before any computing, if the joint region is not defined
        if pore_reference is not None:
            raise ValueError(f"a pore reference cannot be used with analysis: {mode}")
    out = Path(out_dir)
    if not full and (out / "run.json").exists() and (out / "tables" / "branches.csv").exists():
        raise ValueError(f"{out} holds a full analysis, which a tunnels-only run would overwrite. The joint tunnels of an analysed specimen need "
                         f"no new analysis: `bonecanalnet tunnels {out}`. Or choose another output folder.")
    if full and (out / "run.json").exists():                # the whole network and the joint tunnels never share a result folder
        try:
            old_mode = str(json.loads((out / "run.json").read_text(encoding="utf-8")).get("config", {}).get("analysis", "full")).lower()
        except (OSError, ValueError):
            old_mode = mode
        if old_mode in ("full", "joint_tunnels") and old_mode != mode:
            raise ValueError(f"{out} holds the results of `analysis: {old_mode}`; `analysis: {mode}` would overwrite them. Choose another output folder.")
    out.mkdir(parents=True, exist_ok=True)
    specimen = specimen or Path(volume_path).stem
    fh = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    wc = _WarningCollector()
    log.addHandler(fh)
    log.addHandler(wc)
    log.setLevel(logging.INFO)
    timer = Timer()
    t_start = time.perf_counter()
    be = None
    try:
        be = Backend.from_config(cfg)
        # a scratch folder of its own for every run, so that specimens analysed in parallel never share files
        scratch = Path(cfg.scratch_dir) / f"bonecanalnet_{specimen}_{os.getpid()}" if cfg.scratch_dir else out / "_scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        be.scratch = str(scratch)
        be.slab = int(cfg.chunk)
        log.info("BoneCanalNet %s | specimen %s | backend %s, %d threads", __version__, specimen,
                 f"gpu {be.gpu_name}" if be.cp is not None else "cpu", be.threads)
        aux = seg_info = None
        with timer("load volume"):
            vol = CT.load_grey(volume_path, cfg)
            vol, repaired = CT.repair_slices(vol, cfg)          # placeholder slices in the stack
            kind = str(cfg.input).lower()
            if kind == "auto":
                kind = "segmentation" if CT.looks_binary(vol) else "ct"
            meta_scan = CT.scan_metadata(volume_path)
            if meta_scan and cfg.voxel_size == 1.0 and cfg.unit == "vox":
                cfg.voxel_size, cfg.unit = meta_scan["voxel_size"], meta_scan["unit"]
                log.info("voxel size %.6g %s read from %s", cfg.voxel_size, cfg.unit, meta_scan["sidecar"])
        grey = None
        if kind == "ct":
            if pore_reference is not None:
                raise ValueError("a pore reference can only be used with a bone segmentation as input")
            with timer("bone segmentation (CT)"):
                grey = vol
                vol, aux, seg_info = CT.segment(grey, cfg, out / "segmentation", scratch)
                try:
                    CT.qc_figure(grey, vol, seg_info, out / "figures" / "segmentation_qc.png", cfg.voxel_size, cfg.unit)
                except Exception as e:
                    log.warning("segmentation figure failed: %s", e)
                seg_info.pop("_hist", None)
                if cfg.save_labels:
                    save_tiff(out / "segmentation" / "bone_mask.tif", np.asarray(vol), cfg.voxel_size, cfg.unit)
                cfg.bone_value = None
        with timer("prepare"):
            ref = load_volume(pore_reference, None) if pore_reference is not None else None
            if ref is not None and tuple(ref.shape) != tuple(vol.shape):
                raise ValueError(f"reference pores {ref.shape} and bone volume {vol.shape} differ in shape")
            down = int(getattr(cfg, "downsample", 1) or 1)
            if down > 1:
                vol = _downsample(vol, down, cfg.bone_value)
                if aux is not None:
                    if aux["stride"] % down == 0:
                        aux["stride"] //= down
                    else:
                        aux["wall"] = aux["grey"] = None
                if ref is not None:
                    ref = _downsample(ref, down, None)
                cfg.voxel_size *= down
                log.info("analysis down-sampled x%d -> shape %s, voxel %.4g", down, vol.shape, cfg.voxel_size)
        with timer("find bones"):
            rois, nearest, c, binfo = S.find_bones(vol, cfg, be, aux)
            parts = binfo.pop("_labels", None)
            pieces = binfo.pop("_pieces", None)
            save_tiff(out / "labels" / "bone_index_coarse.tif", nearest.astype(np.uint8), cfg.voxel_size * c, cfg.unit)
        if not rois:
            raise RuntimeError("no bone found in the volume")
        release_memory()
        results = []
        for roi in rois:
            nvox = float(np.prod([s.stop - s.start for s in roi.bbox]))
            if nvox > cfg.max_bbox_voxels:
                log.warning("%s: bounding box has %.2e voxels (> max_bbox_voxels). Expect ~10 bytes/voxel "
                            "of RAM; consider `downsample: 2`.", roi.name, nvox)
            results.append(analyze_bone(vol, roi, nearest, c, cfg, be, timer, out, ref, aux,
                                        (binfo.get("anatomy") or {}).get(roi.name), parts))
            release_memory()
        # ------------------------------------------------------------- tables
        cat = lambda key: pd.concat([r[key] for r in results if len(r[key])], ignore_index=True) \
            if any(len(r[key]) for r in results) else pd.DataFrame()
        tables = {k: cat(k) for k in ("branches", "nodes", "pore_components", "network_components",
                                      "transcortical_paths", "mouths", "profiles", "distributions", "snow_pores",
                                      "snow_throats", "regions")}
        rows = [r["metrics"] for r in results]
        rows.append(pooled_metrics(rows, tables["branches"]) if full else {"bone": "all"})
        summary = pd.DataFrame(rows)
        summary.insert(0, "specimen", specimen)
        summary.insert(2, "voxel_size", cfg.voxel_size)
        summary.insert(3, "unit", cfg.unit)
        (out / "tables").mkdir(exist_ok=True)
        summary.to_csv(out / "summary.csv", index=False)
        for k, t in tables.items():
            if len(t):
                t.insert(0, "specimen", specimen)
                # the per-branch / per-node tables have 10^5-10^6 rows: seven significant digits keep them compact
                t.to_csv(out / "tables" / f"{k}.csv", index=False, float_format="%.7g" if k in BIG_TABLES else None)
        for r in results:
            if r.get("surface") is not None:
                (out / "network").mkdir(exist_ok=True)
                np.savez_compressed(out / "network" / f"{r['roi'].name}_surface_regions.npz", **r["surface"])
            p = r["points"]
            if p:
                (out / "network").mkdir(exist_ok=True)
                np.savez_compressed(out / "network" / f"{r['roi'].name}_skeleton_points.npz",
                                    **{k: (v.astype("U16") if k == "cls" else v) for k, v in p.items()})
        # ---------------------------------------------------- statistics / figures
        from . import plots as PL
        from . import stats as ST
        st_tables, figs = {}, {}
        if full:
            with timer("statistics"):
                st_tables = ST.single_volume(tables["branches"], cfg)
                for k, t in st_tables.items():
                    if len(t):
                        t.to_csv(out / "tables" / f"stats_{k}.csv", index=False)
            try:
                from . import viz3d as V3
                with timer("figures"):
                    figs = PL.all_figures(results, summary, tables, st_tables, cfg, out / "figures")
                if cfg.make_3d:
                    with timer("3D visualisation"):
                        figs.update(V3.all_views(results, cfg, out))
            except Exception as e:
                log.exception("visualisation failed: %s", e)
        if pieces is not None and cfg.make_report:
            try:
                PL.bones_figure(pieces[0], pieces[1], [r.name for r in rois], binfo, cfg.voxel_size * c, cfg.unit, out / "figures" / "bones.png")
                figs["bones"] = str(out / "figures" / "bones.png")
            except Exception as e:
                log.warning("overview of the bones could not be drawn: %s", e)
        if (out / "figures" / "segmentation_qc.png").exists():
            figs["segmentation_qc"] = str(out / "figures" / "segmentation_qc.png")
        bd = be.describe()
        if bd.get("gpu_share") is not None:
            log.info("GPU use: %.0f %% of the distance / thickness computations on %s (%.0f s on the GPU, %.0f s on the CPU; tiles up to "
                     "%d voxels, %d tiles, peak %.1f GB GPU memory, %d out-of-memory retries)%s", 100 * bd["gpu_share"], be.gpu_name,
                     bd["gpu_seconds"], bd["cpu_seconds_distance"], bd["gpu_tile_side"], bd["gpu_tiles"],
                     bd["gpu_peak_gb"], bd["gpu_oom_retries"],
                     "" if not bd["cpu_reasons"] else " | done on the CPU: " + ", ".join(f"{k} ({v}x)" for k, v in bd["cpu_reasons"].items()))
        meta = {"specimen": specimen, "input": str(volume_path), "shape": list(vol.shape),
                "pore_reference": str(pore_reference) if pore_reference is not None else None,
                "config": cfg.to_dict(), "backend": bd, "bones": binfo, "input_kind": kind, "repaired_slices": repaired,
                "segmentation": seg_info,
                "qc": [r["qc"] for r in results], "warnings": list(dict.fromkeys(wc.messages)),
                "timing": timer.rows, "total_seconds": round(time.perf_counter() - t_start, 1),
                "versions": _versions(), "platform": platform.platform()}
        (out / "run.json").write_text(json.dumps(meta, indent=1, default=_json), encoding="utf-8")
        if mode != "full":                                    # the tunnel tables, label volumes and tunnel report of this specimen
            with timer("joint tunnels"):
                TU.analyse_specimen(out)
            meta["timing"], meta["total_seconds"] = timer.rows, round(time.perf_counter() - t_start, 1)
            (out / "run.json").write_text(json.dumps(meta, indent=1, default=_json), encoding="utf-8")
        if full and cfg.make_report:
            try:
                from . import report as R
                R.write(out, specimen, summary, tables, st_tables, figs, meta, cfg)
            except Exception as e:
                log.exception("report failed: %s", e)
        log.info("done in %.1f s -> %s", time.perf_counter() - t_start, out)
        return summary
    finally:
        work = (locals().get("aux") or {}).get("mask_path")
        if work:                                   # working copy of the bone mask
            vol = grey = None
            gc.collect()
            try:
                Path(work).unlink()
            except OSError:                        # still mapped (Windows): retried by the backend clean-up
                if be is not None:
                    be._stale.append(work)
        if be is not None:
            be.close()                                 # GPU memory back to the system
            be.cleanup()
            try:
                (locals().get("scratch") or out / "_scratch").rmdir()
            except OSError:
                pass
        log.removeHandler(fh)
        log.removeHandler(wc)
        fh.close()


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _versions():
    import importlib
    v = {"bonecanalnet": __version__, "analysis": ANALYSIS_VERSION, "python": platform.python_version()}
    for mod in ("numpy", "scipy", "skimage", "skan", "porespy", "networkx", "pandas", "edt", "cc3d", "cupy",
                "statsmodels", "pyvista", "plotly"):
        try:
            mm = importlib.import_module(mod)
            v[mod] = getattr(mm, "__version__", "installed")
        except Exception:
            pass
    return v
