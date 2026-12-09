"""Study-level analysis: what characterises one condition, and how two
conditions differ - overall and region by region.

Three steps, each usable on its own (see ``cli.py``):

``describe``   one condition: specimen-level descriptors with confidence
               intervals, differences between the bones of a specimen, how
               the structure changes with distance from the joint, regional
               mean maps, relations between descriptors, unusual specimens.
``compare``    two conditions: differences with effect sizes, confidence
               intervals and permutation p-values; equivalence ("similar");
               region-wise tests with family-wise error control (max-statistic
               permutation test); tests of where along the bone the difference
               is concentrated; interactive 3D maps.
``run_study``  raw volumes -> analysis of every specimen -> ``describe`` for
               each condition -> ``compare``.

The specimen is the unit of observation throughout.
"""
from __future__ import annotations

import json
import os
import logging
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

from . import cohort as CO, regions as RG

log = logging.getLogger("bonecanalnet")

# descriptor -> (name for readers, what it means)
PLAIN = {
    "BV/TV": ("Bone volume fraction", "how much of the space inside the bone is filled with bone"),
    "Po.V/Ti.V": ("Porosity", "how much of the space inside the bone is connected pore space (marrow space)"),
    "Po.Dm_mean": ("Pore diameter", "mean width of the pore spaces (trabecular separation)"),
    "B.Th_mean": ("Bone thickness", "mean thickness of the bone struts and walls (trabeculae and cortex)"),
    "Po.S/Po.V": ("Pore surface per pore volume", "how finely divided the pore space is"),
    "BS/BV": ("Bone surface per bone volume", "how finely divided the bone is; high values mean thin, plate- or rod-like bone"),
    "Po.Le_density": ("Pore-network length density", "total length of pore channels per tissue volume"),
    "N.junctions/Ti.V": ("Junction density", "number of branching points of the pore network per tissue volume"),
    "Conn.D": ("Connectivity of the pore space", "number of closed loops of the pore network per tissue volume"),
    "B.Conn.D": ("Connectivity of the bone", "number of closed loops of the bone framework per tissue volume (trabecular connectivity)"),
    "orient_DA": ("Anisotropy of the pore network", "0 = channels run in all directions, 1 = all channels are parallel"),
    "orient_frac_longitudinal": ("Share of channels along the bone axis", "fraction of the network length within 30 degrees of the long axis"),
    "tortuosity_median": ("Tortuosity", "how winding the channels are (1 = straight)"),
    "largest_component_length_fraction": ("Share of the network in one system", "1 = the pore space is one connected system"),
    "dist_to_pore_mean": ("Distance from bone to the nearest pore", "how far bone tissue lies from the pore space"),
}
PRIMARY = list(PLAIN)
# descriptors of the standard stretch (the same distance from the joint in every specimen), from the regional tables
PLAIN.update({k: (v[0], v[3]) for k, v in RG.DESCRIPTORS.items()})
STANDARD = list(RG.DESCRIPTORS)
REGION_LEVELS = {"axial": ["bone", "ax"], "map_all": ["bone", "ax", "sector"], "map_zone": ["bone", "zone", "ax", "sector"],
                 "axial_zone": ["bone", "zone", "ax"]}
MIN_SAMPLES = 40          # lattice samples a region must hold in every specimen


# ====================================================================== loading
def same_snow_grid(summary):
    """SNOW2 descriptors depend on the grid they were computed on.  If the
    bones of a study did not all use the same reduction factor, the ``snow_*``
    descriptors are removed (set to NaN) so that they are never compared.
    Returns (summary, factors found)."""
    if "snow_downsample" not in summary.columns:
        return summary, []
    f = summary.loc[summary.bone != "all", "snow_downsample"].dropna()
    factors = sorted(int(x) for x in pd.unique(f))
    if len(factors) > 1:
        summary = summary.copy()
        cols = [c for c in summary.columns if c.startswith("snow_") and c != "snow_downsample"]
        summary[cols] = np.nan
        log.warning("SNOW2 was computed on different grids (reduction factors %s): its descriptors are left out of all comparisons. "
                    "Set `snow_downsample` to one number and run the study again.", factors)
    return summary, factors


def load(manifest_csv, group="group"):
    """Collect the per-specimen outputs listed in a manifest."""
    man = pd.read_csv(manifest_csv)
    for c in ("specimen", "output_dir"):
        if c not in man.columns:
            raise ValueError(f"manifest lacks the column '{c}' (use the manifest written by `bonecanalnet batch` / `study`)")
    if group not in man.columns:
        raise ValueError(f"manifest lacks the grouping column '{group}'")
    if "status" in man.columns:
        bad = man[man.status != "ok"]
        if len(bad):
            log.warning("skipping %d specimen(s) whose analysis failed: %s", len(bad), ", ".join(map(str, bad.specimen)))
        man = man[man.status == "ok"]
    man = man.copy()
    man[group] = man[group].astype(str)
    summary, branches = CO.collect(man)
    for c in man.columns:
        if c not in summary.columns and c not in ("volume", "output_dir", "status", "message", "bones"):
            summary[c] = summary.specimen.map(dict(zip(man.specimen.astype(str), man[c])))
    summary["specimen"] = summary.specimen.astype(str)
    summary, snow_factors = same_snow_grid(summary)
    regs, seg, frames = [], [], []
    for r in man.itertuples():
        d = Path(r.output_dir)
        f = d / "tables" / "regions.csv"
        if f.exists():
            t = pd.read_csv(f)
            t["specimen"] = str(r.specimen); t[group] = getattr(r, group)
            regs.append(t)
        meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
        s = dict(meta.get("segmentation") or {})
        s.pop("classes_below_bone", None)
        seg.append({"specimen": str(r.specimen), group: getattr(r, group), "input_kind": meta.get("input_kind", "segmentation"),
                    "backend": (meta.get("backend") or {}).get("backend", "cpu"),
                    "naming": (meta.get("bones") or {}).get("naming"), "n_warnings": len(meta.get("warnings", [])), **s})
        for q in meta.get("qc", []):
            fr = q.get("frame", {})
            frames.append({"specimen": str(r.specimen), "bone": q["bone"], "frame_quality": fr.get("frame_quality", "scanner"),
                           "joint_sign": fr.get("joint_sign", 0), "open_end_sealed": q.get("open_end_sealed", False),
                           "scan_edge_closed": q.get("scan_edge_closed", False), "envelope_growth": q.get("envelope_growth")})
    cfg0 = json.loads((Path(man.output_dir.iloc[0]) / "run.json").read_text(encoding="utf-8"))["config"]
    regions = pd.concat(regs, ignore_index=True) if regs else pd.DataFrame()
    cov = pd.DataFrame()
    if len(regions):
        # The last slices of a bone hold only part of a cross-section (the scan or the saw cuts the shaft obliquely): mostly
        # cortex, so their bone fraction is too high.  They are removed here, once, for everything that follows.
        cov = coverage(regions)
        last = cov.set_index(["specimen", "bone"]).complete_slices
        keep = regions.ax.values < last.reindex(pd.MultiIndex.from_frame(regions[["specimen", "bone"]])).values
        regions = regions[keep].reset_index(drop=True)
    return {"manifest": man, "summary": summary, "branches": branches, "regions": regions, "coverage": cov,
            "segmentation": pd.DataFrame(seg), "frames": pd.DataFrame(frames), "config": cfg0, "group": group, "snow_factors": snow_factors}


# ============================================================== permutation tools
def _labelings(n, na, max_perm=10000, seed=0):
    """Index sets of group A for a permutation test: all of them if few, else a random sample (observed first)."""
    if comb(n, na) <= max_perm:
        return [np.array(c) for c in combinations(range(n), na)], True
    rng = np.random.default_rng(seed)
    out = [np.arange(na)]
    for _ in range(max_perm - 1):
        out.append(np.sort(rng.permutation(n)[:na]))
    return out, False


def _welch_t(X, ia, ib):
    a, b = X[ia], X[ib]
    va, vb = a.var(0, ddof=1) / len(ia), b.var(0, ddof=1) / len(ib)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (b.mean(0) - a.mean(0)) / np.sqrt(va + vb)
    return np.where(np.isfinite(t), t, 0.0)


def max_t_test(Xa, Xb, max_perm=10000, seed=0, return_max=False):
    """Two-group comparison of many variables at once (columns), with
    family-wise error control by the permutation distribution of the largest
    |t| (Westfall & Young; Nichols & Holmes 2002).  Returns per-column t,
    uncorrected permutation p and corrected p."""
    X = np.vstack([Xa, Xb]).astype(float)
    n, na = len(X), len(Xa)
    labs, exact = _labelings(n, na, max_perm, seed)
    allidx = np.arange(n)
    t0 = _welch_t(X, allidx[:na], allidx[na:])
    cnt_unc = np.zeros(X.shape[1]); cnt_fwe = np.zeros(X.shape[1])
    maxdist = np.zeros(len(labs))
    for k, ia in enumerate(labs):
        mask = np.ones(n, bool); mask[ia] = False
        t = np.abs(_welch_t(X, ia, allidx[mask]))
        cnt_unc += t >= np.abs(t0) * (1 - 1e-9)
        maxdist[k] = t.max() if t.size else 0.0
        cnt_fwe += maxdist[k] >= np.abs(t0) * (1 - 1e-9)
    m = len(labs)                                             # the observed labelling is always among them
    if return_max:
        return t0, cnt_unc / m, cnt_fwe / m, m, maxdist
    return t0, cnt_unc / m, cnt_fwe / m, m


def sign_flip_p(d, max_perm=10000, seed=0):
    """One-sample / paired permutation test of mean(d) = 0 by sign flipping."""
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    n = len(d)
    if n < 3 or np.allclose(d, 0):
        return np.nan
    obs = abs(d.mean())
    if 2 ** n <= max_perm:
        signs = np.array([[1 if (k >> i) & 1 else -1 for i in range(n)] for k in range(2 ** n)])
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(max_perm, n)); signs[0] = 1
    return float((np.abs((signs * d).mean(1)) >= obs * (1 - 1e-9)).mean())


def tost_p(a, b, margin):
    """Equivalence test (two one-sided Welch tests): p < 0.05 means the
    difference of means lies within +-margin."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if not np.isfinite(se) or se == 0 or margin <= 0:
        return np.nan
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = b.mean() - a.mean()
    p1 = sst.t.sf((d + margin) / se, df)        # H0: d <= -margin
    p2 = sst.t.cdf((d - margin) / se, df)       # H0: d >= +margin
    return float(max(p1, p2))


def _ci_mean(x, level=0.95):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    h = sst.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def _ci_diff_pct(a, b, n_boot=4000, seed=0):
    """Bootstrap 95 % interval of the difference of means, in percent of mean(a)."""
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), (n_boot, len(a))); ib = rng.integers(0, len(b), (n_boot, len(b)))
    ma, mb = a[ia].mean(1), b[ib].mean(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = 100 * (mb - ma) / ma
    d = d[np.isfinite(d)]
    return tuple(np.percentile(d, [2.5, 97.5])) if len(d) else (np.nan, np.nan)


# =========================================================== specimen-level tests
def _welch_p(a, b):
    """Welch's t-test, given for reference next to the permutation test.  SciPy warns when the values of a
    condition are equal up to rounding; the permutation test, which decides, is not affected."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(sst.ttest_ind(a, b, equal_var=False).pvalue)


def specimen_tests(summary, group, ref, other, metrics=None, margin_pct=10.0, seed=0):
    """Two-condition comparison of specimen-level descriptors, per bone."""
    from statsmodels.stats.multitest import multipletests
    metrics = [m for m in (metrics or CO.KEY_METRICS) if m in summary.columns]
    rows = []
    for bone, d in summary.groupby("bone"):
        for m in metrics:
            a = d.loc[d[group] == ref, m].dropna().values.astype(float)
            b = d.loc[d[group] == other, m].dropna().values.astype(float)
            if min(len(a), len(b)) < 2 or not np.isfinite(a.mean()) or (a.std() == 0 and b.std() == 0 and a.mean() == b.mean()):
                continue                                              # nothing to compare: the same constant in both conditions
            lo, hi = _ci_diff_pct(a, b, seed=seed)
            p = CO.permutation_p(a, b, seed=seed)
            rows.append({"bone": bone, "metric": m, "label": PLAIN.get(m, (m,))[0], f"mean_{ref}": a.mean(), f"sd_{ref}": a.std(ddof=1),
                         f"mean_{other}": b.mean(), f"sd_{other}": b.std(ddof=1), "n_ref": len(a), "n_other": len(b),
                         "diff_pct": 100 * (b.mean() - a.mean()) / a.mean() if a.mean() else np.nan, "ci_lo_pct": lo, "ci_hi_pct": hi,
                         "hedges_g": CO.hedges_g(a, b), "p": p, "p_welch": _welch_p(a, b),
                         "p_equivalence": tost_p(a, b, abs(a.mean()) * margin_pct / 100)})
    out = pd.DataFrame(rows)
    if not len(out):
        return out
    out["q_fdr"] = np.nan
    out["q_equivalence"] = np.nan
    for bone, idx in out.groupby("bone").groups.items():
        out.loc[idx, "q_fdr"] = multipletests(out.loc[idx, "p"], method="fdr_bh")[1]
        pe = out.loc[idx, "p_equivalence"]
        ok = pe.notna()
        if ok.any():
            out.loc[pe.index[ok], "q_equivalence"] = multipletests(pe[ok], method="fdr_bh")[1]
    # "similar" is claimed like "different": after correction for the number of descriptors of the bone,
    # and only with at least three specimens per condition
    eq = (out.q_equivalence < 0.05) & (out.n_ref >= 3) & (out.n_other >= 3)
    # a difference can be statistically clear and still smaller than the margin: say both
    out["verdict"] = np.where(out.q_fdr < 0.05, np.where(eq, "different, but within the margin", "different"), np.where(eq, "similar", "inconclusive"))
    return out


# ============================================= the same stretch of bone in every specimen
def coverage(regions):
    """How far from the joint end each bone of each specimen was scanned.

    A scan cuts the shaft where the field of view (or the saw) ends, so the
    last slices of the regional grid hold only part of a cross-section.
    Going back from the far end, slices are dropped while they hold less than
    90 % of the tissue of the slice before them.  Returns, per specimen and
    bone, the number of slices and of complete slices."""
    ax = RG.derive(regions, ["specimen", "bone", "ax"])
    rows = []
    for (sp, bone), d in ax.groupby(["specimen", "bone"], sort=False):
        d = d.sort_values("ax")
        n, a = d.n.values.astype(float), d.ax.values.astype(int)
        k = len(n)
        while k > 1 and n[k - 1] < 0.9 * n[k - 2]:
            k -= 1
        rows.append({"specimen": sp, "bone": bone, "slices": int(a[-1]) + 1, "complete_slices": int(a[k - 1]) + 1})
    return pd.DataFrame(rows)


def standard_region(regions, group, cov=None):
    """Descriptors of the stretch of each bone that every specimen covers
    completely: from the joint end to the shortest complete length among the
    specimens.  Whole-bone descriptors depend on how much of the shaft a scan
    happens to include; these do not.  Returns (values per specimen and bone,
    coverage table, {bone: number of slices used})."""
    if not len(regions):
        return pd.DataFrame(), pd.DataFrame(), {}
    cov = coverage(regions) if cov is None or not len(cov) else cov.copy()
    cov = cov[cov.specimen.isin(set(regions.specimen)) & cov.bone.isin(set(regions.bone))]
    common = cov.groupby("bone").complete_slices.min().to_dict()
    R = regions[regions.ax < regions.bone.map(common)]
    vals = RG.derive(R, ["specimen", group, "bone"])
    vals["slices_used"] = vals.bone.map(common)
    cov["slices_used"] = cov.bone.map(common)
    return vals, cov, common


# ================================================================ regional tables
def region_values(regions, group, by):
    """Descriptors per specimen and region (``by``)."""
    return RG.derive(regions, ["specimen", group] + by)


def _complete(long, desc, by, specimens):
    """Specimens x regions matrix of one descriptor, regions that are valid in every specimen."""
    ok = long[(long.n >= MIN_SAMPLES) & long[desc].notna()]
    piv = ok.pivot_table(index="specimen", columns=by, values=desc, aggfunc="first").reindex(specimens)
    return piv.loc[:, piv.notna().all(axis=0)]


def regional_tests(regions, group, ref, other, level="map_all", max_perm=10000, seed=0):
    """Region-wise comparison of two conditions for every regional descriptor,
    one family of tests per bone and descriptor (max-t correction within it)."""
    from statsmodels.stats.multitest import multipletests
    by = REGION_LEVELS[level]
    long = region_values(regions, group, by)
    gmap = dict(zip(long.specimen, long[group]))
    spec = sorted(gmap)
    sa = [s for s in spec if gmap[s] == ref]; sb = [s for s in spec if gmap[s] == other]
    rows, maxima = [], []
    for bone, lb in long.groupby("bone"):
        for desc in RG.DESCRIPTORS:
            M = _complete(lb, desc, [c for c in by if c != "bone"], sa + sb)
            if M.shape[1] == 0 or len(sa) < 2 or len(sb) < 2:
                continue
            Xa, Xb = M.loc[sa].values, M.loc[sb].values
            t, p_unc, p_fwe, n_perm, md = max_t_test(Xa, Xb, max_perm, seed, return_max=True)
            maxima.append(md)
            ma, mb = Xa.mean(0), Xb.mean(0)
            sp = np.sqrt(((len(sa) - 1) * Xa.var(0, ddof=1) + (len(sb) - 1) * Xb.var(0, ddof=1)) / (len(sa) + len(sb) - 2))
            with np.errstate(invalid="ignore", divide="ignore"):
                g = (mb - ma) / sp * (1 - 3 / (4 * (len(sa) + len(sb)) - 9))
                dp = 100 * (mb - ma) / ma
            dp = np.where(np.isfinite(dp), dp, np.nan)
            q = multipletests(p_unc, method="fdr_bh")[1]
            keys = M.columns.to_frame(index=False) if isinstance(M.columns, pd.MultiIndex) else pd.DataFrame({M.columns.name: M.columns})
            keys = keys.assign(bone=bone, descriptor=desc, level=level, mean_ref=ma, mean_other=mb, sd_ref=Xa.std(0, ddof=1), sd_other=Xb.std(0, ddof=1),
                               diff_pct=dp, hedges_g=np.where(np.isfinite(g), g, np.nan), t=t, p=p_unc, p_fwe=p_fwe, q_fdr=q,
                               n_regions=M.shape[1], n_perm=n_perm)
            rows.append(keys)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    # correction across all maps of this level (every bone and descriptor): the same relabelings were used for each
    gmax = np.max(np.vstack(maxima), axis=0)
    out["p_fwe_all_maps"] = [(gmax >= abs(v) * (1 - 1e-9)).mean() for v in out.t.values]
    out["n_maps"] = len(maxima)
    return out


# Share of the 5 % error rate given to each way of dividing the bone (they add up to 1).  The slices along
# the bone are the primary regional analysis: the largest regions, the best-behaved statistics, and the
# question a study asks first (at which distance from the joint do the conditions differ?).  The three finer
# divisions localise a difference (which depth, which side) and share the other half.
REGION_SHARE = {"axial": 1 / 2, "axial_zone": 1 / 6, "map_all": 1 / 6, "map_zone": 1 / 6}


def global_correction(regional, share=None):
    """One family for the whole regional analysis.

    The regions are tested in several ways of dividing the bone (slices;
    slices by depth zone; slice x sector maps; maps by depth zone).  Within
    each way, ``p_fwe_all_maps`` is already corrected over all its regions,
    descriptors and bones (largest statistic under relabeling).  A study looks
    at all ways, so a finding is called firm only if it survives one more
    step, a Bonferroni correction over the ways with fixed shares:
    ``p_fwe_global = min(1, p_fwe_all_maps / share)``, ``share`` from
    ``REGION_SHARE`` (rescaled to the ways that were tested).  The chance of
    one or more false firm findings in the whole regional analysis is then at
    most 5 %, whatever the dependence between the ways.

    Why not one largest statistic over everything: the finest division (many
    small regions, few voxels each) has the heaviest-tailed statistics and
    would set the bar for the coarse ones, where real effects are easiest to
    see.  The shares were fixed on synthetic cohorts before use on real data
    and must not be tuned to a data set."""
    share = share or REGION_SHARE
    present = [lv for lv, t in regional.items() if len(t) and "p_fwe_all_maps" in t]
    total = sum(share.get(lv, 0.0) for lv in present)
    for lv in present:
        t = regional[lv]
        w = share.get(lv, 0.0) / total if total > 0 else 1.0 / len(present)
        t["alpha_share"] = w
        t["p_fwe_global"] = np.minimum(1.0, t.p_fwe_all_maps.values / w) if w > 0 else 1.0
        t["n_levels"] = len(present)
    return regional
    gall = np.max(np.vstack(g), axis=0)
    for t in regional.values():
        if len(t):
            t["p_fwe_global"] = [(gall >= abs(v) * (1 - 1e-9)).mean() for v in t.t.values]
            t["n_levels"] = len(g)
    return regional


def axial_trends(regions, group):
    """Per specimen and bone: slope of each descriptor along the bone (per unit
    distance from the joint) and the near-joint minus far contrast, over the
    part of the bone present in all specimens."""
    long = region_values(regions, group, ["bone", "ax"])
    step = regions.groupby("ax").ax_lo.first()
    rows = []
    for bone, lb in long.groupby("bone"):
        spec = sorted(lb.specimen.unique())
        for desc in RG.DESCRIPTORS:
            M = _complete(lb, desc, ["ax"], spec)
            if M.shape[1] < 4:
                continue
            x = np.array([step.get(a, np.nan) for a in M.columns], float)
            x = x + 0.5 * (x[1] - x[0]) if len(x) > 1 else x
            third = max(1, M.shape[1] // 3)
            for s in spec:
                y = M.loc[s].values
                sl = np.polyfit(x, y, 1)[0]
                rows.append({"specimen": s, "bone": bone, "descriptor": desc, "slope": sl, "mean": y.mean(),
                             "slope_rel_pct": 100 * sl / y.mean() if y.mean() else np.nan,
                             "near_minus_far": y[:third].mean() - y[-third:].mean(),
                             "near_minus_far_pct": 100 * (y[:third].mean() - y[-third:].mean()) / y.mean() if y.mean() else np.nan,
                             "length_used": x[-1] + (x[1] - x[0]) / 2})
    out = pd.DataFrame(rows)
    if len(out):
        out[group] = out.specimen.map(dict(zip(long.specimen, long[group])))
    return out


# ==================================================================== describe
def _sd(x):
    """Standard deviation between specimens; exactly 0 when the values are equal up to rounding of the computer."""
    if len(x) < 2:
        return np.nan
    s = float(np.std(x, ddof=1))
    return 0.0 if s <= 1e-12 * float(np.max(np.abs(x))) else s


def describe_condition(data, level, margin_outlier=3.5):
    """Tables that characterise one condition."""
    g = data["group"]
    S = data["summary"][data["summary"][g] == level]
    R = data["regions"][data["regions"][g] == level] if len(data["regions"]) else data["regions"]
    metrics = [m for m in CO.KEY_METRICS if m in S.columns]
    rows = []
    for bone, d in S.groupby("bone"):
        for m in metrics:
            x = d[m].dropna().values.astype(float)
            if len(x) < 1 or not np.isfinite(x).any():
                continue
            lo, hi = _ci_mean(x)
            rows.append({"bone": bone, "metric": m, "label": PLAIN.get(m, (m,))[0], "n": len(x), "mean": x.mean(),
                         "sd": _sd(x), "cv_pct": 100 * _sd(x) / abs(x.mean()) if len(x) > 1 and x.mean() else np.nan,
                         "ci95_lo": lo, "ci95_hi": hi, "median": np.median(x), "min": x.min(), "max": x.max()})
    desc = pd.DataFrame(rows)
    # the same stretch of bone in every specimen of the study
    sv, cov, common = standard_region(data["regions"], g, data.get("coverage"))
    rows = []
    if len(sv):
        for bone, d in sv[sv[g] == level].groupby("bone"):
            for m in STANDARD:
                x = d[m].dropna().values.astype(float)
                if not len(x):
                    continue
                lo, hi = _ci_mean(x)
                rows.append({"bone": bone, "metric": m, "label": PLAIN[m][0], "n": len(x), "mean": x.mean(), "sd": _sd(x),
                             "cv_pct": 100 * _sd(x) / abs(x.mean()) if len(x) > 1 and x.mean() else np.nan, "ci95_lo": lo, "ci95_hi": hi,
                             "median": np.median(x), "min": x.min(), "max": x.max(), "slices_used": common.get(bone)})
    standard = pd.DataFrame(rows)
    # bones of the same specimen compared with each other (paired)
    bones = [b for b in pd.unique(S.bone) if b != "all"]
    pair = []
    for b1, b2 in combinations(bones, 2):
        w = S[S.bone.isin([b1, b2])].pivot_table(index="specimen", columns="bone", values=metrics, aggfunc="first")
        for m in metrics:
            if (m, b1) not in w.columns or (m, b2) not in w.columns:
                continue
            d_ = (w[(m, b2)] - w[(m, b1)]).dropna().values
            if len(d_) < 3:
                continue
            lo, hi = _ci_mean(d_)
            pair.append({"metric": m, "label": PLAIN.get(m, (m,))[0], "bone_a": b1, "bone_b": b2, "n": len(d_), "mean_a": w[(m, b1)].mean(),
                         "mean_b": w[(m, b2)].mean(), "mean_diff": d_.mean(), "ci95_lo": lo, "ci95_hi": hi, "p_paired": sign_flip_p(d_)})
    pair = pd.DataFrame(pair)
    # spatial trends
    tr = axial_trends(R, g) if len(R) else pd.DataFrame()
    trend = []
    if len(tr):
        for (bone, d_), t in tr.groupby(["bone", "descriptor"]):
            lo, hi = _ci_mean(t.near_minus_far_pct.values)
            trend.append({"bone": bone, "descriptor": d_, "label": RG.DESCRIPTORS[d_][0], "n": len(t), "near_minus_far_pct": t.near_minus_far_pct.mean(),
                          "ci95_lo": lo, "ci95_hi": hi, "p": sign_flip_p(t.near_minus_far.values), "length_used": t.length_used.iloc[0]})
    trend = pd.DataFrame(trend)
    # regional means
    maps = {}
    for lv in ("axial", "map_all", "map_zone"):
        if not len(R):
            break
        by = REGION_LEVELS[lv]
        long = region_values(R, g, by)
        spec = sorted(long.specimen.unique())
        parts = []
        for bone, lb in long.groupby("bone"):
            for d_ in RG.DESCRIPTORS:
                M = _complete(lb, d_, [c for c in by if c != "bone"], spec)
                if M.shape[1] == 0:
                    continue
                keys = M.columns.to_frame(index=False) if isinstance(M.columns, pd.MultiIndex) else pd.DataFrame({M.columns.name: M.columns})
                sd = M.std(axis=0, ddof=1).values if len(spec) > 1 else np.full(M.shape[1], np.nan)
                h = sst.t.ppf(0.975, max(len(spec) - 1, 1)) * sd / np.sqrt(len(spec)) if len(spec) > 1 else sd
                with np.errstate(invalid="ignore", divide="ignore"):
                    cv = 100 * sd / np.abs(M.mean(axis=0).values)
                parts.append(keys.assign(bone=bone, descriptor=d_, level=lv, mean=M.mean(axis=0).values, sd=sd, ci95_half=h,
                                         cv_pct=cv, n=len(spec)))
        maps[lv] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    # relations between descriptors across specimens
    whole = CO._whole(S)
    W = S[S.bone == whole].set_index("specimen")[[m for m in PRIMARY if m in S.columns]].dropna(axis=1, how="all")
    corr = W.corr(method="spearman") if len(W) >= 5 else pd.DataFrame()
    # unusual specimens (robust z-score on the primary descriptors)
    out_rows = []
    for bone, d in S.groupby("bone"):
        for m in [m for m in PRIMARY if m in d.columns]:
            x = d.set_index("specimen")[m].dropna().astype(float)
            if len(x) < 8:                 # with fewer specimens the spread itself is too uncertain
                continue
            mad = 1.4826 * np.median(np.abs(x - x.median()))
            if mad > 0:
                z = (x - x.median()) / mad
                for sp, zz in z[np.abs(z) > margin_outlier].items():
                    out_rows.append({"specimen": sp, "bone": bone, "metric": m, "value": x[sp], "group_median": x.median(), "robust_z": zz})
    return {"descriptive": desc, "paired_bones": pair, "trend": trend, "trend_specimens": tr, "maps": maps, "correlation": corr,
            "outliers": pd.DataFrame(out_rows), "n": S.specimen.nunique(), "specimens": sorted(S.specimen.unique()),
            "standard": standard, "coverage": cov, "standard_slices": common}


# ====================================================================== compare
def compare_conditions(data, ref=None, other=None, margin_pct=10.0, max_perm=10000, seed=0):
    g = data["group"]
    levels = list(pd.unique(data["summary"][g]))
    if len(levels) != 2 and (ref is None or other is None):
        raise ValueError(f"the comparison needs two conditions; '{g}' has {len(levels)}: {levels}. Give --reference and --versus.")
    ref = str(ref) if ref is not None else levels[0]
    other = str(other) if other is not None else [l for l in levels if l != ref][0]
    S = data["summary"][data["summary"][g].isin([ref, other])]
    R = data["regions"][data["regions"][g].isin([ref, other])] if len(data["regions"]) else data["regions"]
    na, nb = S[S[g] == ref].specimen.nunique(), S[S[g] == other].specimen.nunique()
    if min(na, nb) < 2:
        raise ValueError(f"at least two specimens per condition are needed ({ref}: {na}, {other}: {nb})")
    res = {"ref": ref, "other": other, "n_ref": na, "n_other": nb, "n_labelings": comb(na + nb, na),
           "p_min": (2 if na == nb else 1) / comb(na + nb, na), "margin_pct": margin_pct}
    res["tests"] = specimen_tests(S, g, ref, other, margin_pct=margin_pct, seed=seed)
    # the same stretch of bone in every specimen (whole-bone values depend on how much shaft a scan includes)
    sv, cov, common = standard_region(R, g, data.get("coverage"))
    res["standard_values"], res["coverage"], res["standard_slices"] = sv, cov, common
    res["standard"] = specimen_tests(sv[sv[g].isin([ref, other])], g, ref, other, metrics=STANDARD, margin_pct=margin_pct, seed=seed) if len(sv) else pd.DataFrame()
    res["regional"] = global_correction({lv: regional_tests(R, g, ref, other, lv, max_perm, seed) for lv in REGION_LEVELS}) if len(R) else {}
    # is the difference concentrated near the joint?  compare the axial trends
    tr = axial_trends(R, g) if len(R) else pd.DataFrame()
    rows = []
    if len(tr):
        for (bone, d_), t in tr.groupby(["bone", "descriptor"]):
            a = t.loc[t[g] == ref, "near_minus_far_pct"].dropna().values; b = t.loc[t[g] == other, "near_minus_far_pct"].dropna().values
            if min(len(a), len(b)) < 2:
                continue
            rows.append({"bone": bone, "descriptor": d_, "label": RG.DESCRIPTORS[d_][0], f"near_minus_far_pct_{ref}": a.mean(),
                         f"near_minus_far_pct_{other}": b.mean(), "difference": b.mean() - a.mean(), "hedges_g": CO.hedges_g(a, b),
                         "p": CO.permutation_p(a, b, seed=seed), "length_used": t.length_used.iloc[0]})
    res["trend"] = pd.DataFrame(rows)
    res["trend_specimens"] = tr
    # segmentation: was bone defined the same way in both conditions?
    seg = data["segmentation"]
    rows = []
    if len(seg) and "threshold" in seg.columns and seg.threshold.notna().any():
        for c in ("threshold", "threshold_relative", "mode_bone", "mode_adjacent", "separability", "bone_fraction_of_scan"):
            if c not in seg.columns:
                continue
            a = seg.loc[seg[g] == ref, c].dropna().values.astype(float); b = seg.loc[seg[g] == other, c].dropna().values.astype(float)
            if min(len(a), len(b)) < 2:
                continue
            rows.append({"quantity": c, f"mean_{ref}": a.mean(), f"mean_{other}": b.mean(),
                         "diff_pct": 100 * (b.mean() - a.mean()) / a.mean() if a.mean() else np.nan,
                         "p": CO.permutation_p(a, b, seed=seed) if (a.std() > 0 or b.std() > 0) else np.nan})
    res["segmentation"] = pd.DataFrame(rows)
    try:
        res["mixed"] = CO.mixed_models(S, data["branches"][data["branches"].specimen.astype(str).isin(set(S.specimen))] if len(data["branches"]) else data["branches"], g)
    except Exception as e:      # pragma: no cover - auxiliary
        log.warning("mixed models skipped: %s", e)
        res["mixed"] = pd.DataFrame()
    return res


def significant_clusters(reg, sector_names, unit, alpha=0.05):
    """Readable summary of the regions that stay significant after correction:
    per bone, descriptor and direction, the range of distances from the joint
    and the sectors involved."""
    if reg is None or not len(reg):
        return pd.DataFrame()
    s = reg[reg.p_fwe < alpha]
    rows = []
    for (bone, desc), d in s.groupby(["bone", "descriptor"]):
        for sign, dd in d.groupby(np.sign(d.diff_pct)):
            secs = sorted(dd.sector.unique()) if "sector" in dd else []
            firm = dd[dd.p_fwe_global < alpha] if "p_fwe_global" in dd else dd.iloc[:0]     # the part that holds over the whole regional analysis
            rows.append({"bone": bone, "descriptor": desc, "label": RG.DESCRIPTORS[desc][0], "direction": "higher" if sign > 0 else "lower",
                         "n_regions": len(dd), "n_tested": int(dd.n_regions.iloc[0]), "ax_from": dd.ax.min(), "ax_to": dd.ax.max(),
                         "sectors": ", ".join(sector_names[i] for i in secs) if secs else "all",
                         "zone": ", ".join(sorted(dd.zone.unique())) if "zone" in dd else "full thickness",
                         "mean_diff_pct": dd.diff_pct.mean(), "min_p_fwe": dd.p_fwe.min(),
                         "min_p_all_maps": dd.p_fwe_all_maps.min() if "p_fwe_all_maps" in dd else np.nan,
                         "min_p_global": dd.p_fwe_global.min() if "p_fwe_global" in dd else (dd.p_fwe_all_maps.min() if "p_fwe_all_maps" in dd else np.nan),
                         "n_maps": int(dd.n_maps.iloc[0]) if "n_maps" in dd else 1,
                         "n_firm": len(firm), "firm_from": firm.ax.min() if len(firm) else np.nan, "firm_to": firm.ax.max() if len(firm) else np.nan})
    return pd.DataFrame(rows)


# ======================================================================= drivers
def _prepare(manifest_csv, group, allow_missing):
    data = load(manifest_csv, group)
    summary, checks = CO.check_consistency(data["manifest"], data["summary"], allow_missing)
    data["summary"], data["checks"] = summary, checks
    keep = set(summary.bone)
    if len(data["regions"]):
        data["regions"] = data["regions"][data["regions"].bone.isin(keep)]
    if len(data["branches"]):
        data["branches"] = data["branches"][data["branches"].bone.isin(keep)]
    for c in checks.itertuples():
        (log.warning if c.level == "warning" else log.info)("study check - %s: %s", c.check, c.message)
    return data


def _grid(data):
    from .config import Config
    cfg = Config.from_dict(data["config"])
    ns = int(cfg.n_sectors)
    F = data["frames"]
    F = F[F.bone.isin(set(data["summary"].bone))] if len(F) else F
    anatomical = len(F) > 0 and F.frame_quality.astype(str).str.startswith("anat").all()
    return {"step": cfg.vox(cfg.region_axial_step) * cfg.voxel_size, "shell": cfg.vox(cfg.region_shell_depth) * cfg.voxel_size,
            "ns": ns, "voxel_size": cfg.voxel_size, "unit": cfg.unit, "anatomical": anatomical,
            "sector_names": RG.sector_labels(ns, "anatomical" if anatomical else "relative")}


def _template(data, levels, bones):
    """Specimen whose bones serve as the canvas of the 3D map: first specimen of
    the given condition(s) that has a surface for every bone."""
    from .maps3d import load_surfaces
    man, g = data["manifest"], data["group"]
    for r in man[man[g].isin(levels)].itertuples():
        surf, frames, _ = load_surfaces(r.output_dir, bones)
        if len(surf) == len(bones):
            return str(r.specimen), surf, frames
    return None, {}, {}


def _map_meta(grid, mode, title, subtitle, ref, other=None, note=""):
    from .studyreport import region_unit
    return {"mode": mode, "title": title, "subtitle": subtitle, "ref": ref, "other": other or "", "unit": grid["unit"], "step": round(grid["step"], 6),
            "shell_depth": round(grid["shell"], 6), "n_sectors": grid["ns"], "sector_names": grid["sector_names"], "voxel_size": grid["voxel_size"],
            "units": {d: region_unit(d, grid["unit"]) for d in RG.DESCRIPTORS}, "note": note}


def describe(manifest_csv, out_dir, group="group", levels=None, allow_missing=False):
    """Characterise each condition (or the ones in ``levels``).  One folder per condition."""
    from . import maps3d, studyreport as SR
    data = _prepare(manifest_csv, group, allow_missing)
    grid = _grid(data)
    out_dir = Path(out_dir)
    done = {}
    bones = [b for b in pd.unique(data["summary"].bone) if b != "all"]
    for lv in (levels or list(pd.unique(data["summary"][group]))):
        lv = str(lv)
        out = out_dir / ("condition_" + "".join(c if c.isalnum() else "_" for c in lv))
        out.mkdir(parents=True, exist_ok=True)
        d = describe_condition(data, lv)
        d["descriptive"].to_csv(out / "descriptive_statistics.csv", index=False)
        if len(d["standard"]):
            d["standard"].to_csv(out / "standard_stretch_statistics.csv", index=False)
        d["paired_bones"].to_csv(out / "bones_compared.csv", index=False)
        d["trend"].to_csv(out / "trend_along_bone.csv", index=False)
        d["outliers"].to_csv(out / "unusual_specimens.csv", index=False)
        for k, t in d["maps"].items():
            if len(t):
                t.to_csv(out / f"regional_means_{k}.csv", index=False)
        if len(d["correlation"]):
            d["correlation"].to_csv(out / "descriptor_correlations.csv")
        S = data["summary"][data["summary"][group] == lv]
        R = data["regions"][data["regions"][group] == lv] if len(data["regions"]) else data["regions"]
        figs = {"dots": SR.dots_figure(S, group, [lv], [SR.C_REF], out / "figures" / "specimens.png")}
        if len(R):
            figs["profiles"] = SR.profile_figure(R, group, [lv], [SR.C_REF], None, grid["unit"], out / "figures" / "profiles_along_bone.png")
            figs["unrolled"] = SR.unrolled_figure(d["maps"].get("map_all"), "mean", grid["sector_names"], grid["step"], grid["unit"],
                                                  out / "figures" / "regional_means.png", f"Regional means, {lv}", div=False, sig=False)
        figs["corr"] = SR.corr_figure(d["correlation"], out / "figures" / "descriptor_correlations.png")
        map_html = None
        if len(R) and d["maps"].get("map_all") is not None and len(d["maps"]["map_all"]):
            tmpl, surf, frames = _template(data, [lv], bones)
            if surf:
                note = ("Sectors are anatomical." if grid["anatomical"] else "Sectors are counted from a reference direction that is not anatomical in every specimen.") + \
                       f" Regions are shown on the bones of specimen {tmpl}; only regions present in all specimens are coloured."
                map_html = maps3d.write(out / "regional_map_3d.html", surf, frames, maps3d.zone_tables(d["maps"]["map_all"], d["maps"].get("map_zone")),
                                        _map_meta(grid, "describe", f"Condition “{lv}”: regional map", f"{d['n']} specimens · canvas: specimen {tmpl}", lv, note=note))
        SR.write_describe(out, data, lv, d, figs, map_html, grid["step"], grid["sector_names"])
        log.info("condition %s (%d specimens) -> %s", lv, d["n"], out / "condition_report.html")
        done[lv] = d
    return done


def compare(manifest_csv, out_dir, group="group", ref=None, other=None, margin_pct=10.0, allow_missing=False, max_perm=10000, seed=0):
    """Compare two conditions.  Writes tables, figures, the 3D map and ``comparison_report.html``."""
    from . import maps3d, studyreport as SR
    data = _prepare(manifest_csv, group, allow_missing)
    grid = _grid(data)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    res = compare_conditions(data, ref, other, margin_pct, max_perm, seed)
    ref, other = res["ref"], res["other"]
    res["step"], res["sector_names"] = grid["step"], grid["sector_names"]
    data["checks"].to_csv(out / "consistency_checks.csv", index=False)
    res["tests"].to_csv(out / "whole_bone_tests.csv", index=False)
    if len(res["standard_values"]):
        res["standard"].to_csv(out / "standard_stretch_tests.csv", index=False)
        res["standard_values"].to_csv(out / "standard_stretch_values.csv", index=False)
        res["coverage"].assign(length_scanned=lambda d: d.slices * grid["step"], length_complete=lambda d: d.complete_slices * grid["step"],
                               length_used=lambda d: d.slices_used * grid["step"], unit=grid["unit"]).to_csv(out / "scanned_length.csv", index=False)
    res["trend"].to_csv(out / "trend_along_bone_tests.csv", index=False)
    res["segmentation"].to_csv(out / "segmentation_comparison.csv", index=False)
    if len(res["mixed"]):
        res["mixed"].to_csv(out / "mixed_models.csv", index=False)
    for lv, t in res["regional"].items():
        if len(t):
            t.to_csv(out / f"regional_tests_{lv}.csv", index=False)
    S = data["summary"][data["summary"][group].isin([ref, other])]
    R = data["regions"][data["regions"][group].isin([ref, other])] if len(data["regions"]) else data["regions"]
    S.to_csv(out / "specimen_descriptors.csv", index=False)
    figs = {"forest": SR.forest_figure(res["tests"], ref, other, margin_pct, out / "figures" / "differences.png"),
            "forest_standard": SR.forest_figure(res["standard"], ref, other, margin_pct, out / "figures" / "differences_standard_stretch.png",
                                                metrics=STANDARD) if len(res["standard"]) else None,
            "dots": SR.dots_figure(S, group, [ref, other], [SR.C_REF, SR.C_OTHER], out / "figures" / "specimens.png")}
    map_html = None
    if len(R):
        figs["profiles"] = SR.profile_figure(R, group, [ref, other], [SR.C_REF, SR.C_OTHER], res["regional"].get("axial"), grid["unit"],
                                             out / "figures" / "profiles_along_bone.png")
        title = f"Difference between the conditions by region ({other} relative to {ref}), full thickness"
        figs["unrolled"] = SR.unrolled_figure(res["regional"].get("map_all"), "diff_pct", grid["sector_names"], grid["step"], grid["unit"],
                                              out / "figures" / "regional_differences.png", title)
        mz = res["regional"].get("map_zone")
        if mz is not None and len(mz):
            for z in ("outer", "inner"):
                figs[f"unrolled_{z}"] = SR.unrolled_figure(mz[mz.zone == z], "diff_pct", grid["sector_names"], grid["step"], grid["unit"],
                                                           out / "figures" / f"regional_differences_{z}.png", f"{z.capitalize()} zone")
        bones = [b for b in pd.unique(S.bone) if b != "all"]
        tmpl, surf, frames = _template(data, [ref], bones)
        if surf and len(res["regional"].get("map_all", [])):
            note = ("Sectors are anatomical. " if grid["anatomical"] else "Sectors are counted from a reference direction that is not anatomical in every specimen. ") + \
                   f"Regions are shown on the bones of specimen {tmpl} ({ref}). 'Corrected p' accounts for all regions of the same bone and descriptor."
            map_html = maps3d.write(out / "difference_map_3d.html", surf, frames, maps3d.zone_tables(res["regional"]["map_all"], mz),
                                    _map_meta(grid, "compare", f"Where do the conditions differ? {other} vs. {ref}",
                                              f"{res['n_ref']} + {res['n_other']} specimens · canvas: specimen {tmpl}", ref, other, note))
    SR.write_compare(out, data, res, figs, map_html)
    log.info("comparison %s vs %s -> %s", other, ref, out / "comparison_report.html")
    res["data"] = data
    return res


def run_study(manifest_csv, out_dir, cfg, group="group", ref=None, other=None, jobs=1, margin_pct=10.0, allow_missing=False, resume=True,
              progress=None, quiet=False, gpus=None):
    """Raw volumes -> per-specimen analysis -> characterisation of every
    condition -> comparison.  ``manifest_csv``: columns specimen, volume, <group>.

    Every specimen is analysed in a process of its own (see ``parallel.py``).
    ``jobs``: specimens at the same time.  ``gpus``: GPU ids to use ("all", a
    list, or None = all visible GPUs) when ``cfg.device`` is not "cpu"; with
    several GPUs give ``jobs`` >= their number.

    ``progress``: optional callable ``(stage, done, total, label)`` with stage
    "noise", "specimens" or "statistics" - for progress bars.  ``quiet``: worker
    processes do not write to the console."""
    from . import ANALYSIS_VERSION, __version__
    from . import parallel as PA

    def tick(stage, done_, total, label=""):
        if progress is not None:
            progress(stage, done_, total, label)
    man = pd.read_csv(manifest_csv)
    for c in ("specimen", "volume", group):
        if c not in man.columns:
            raise ValueError(f"manifest lacks the column '{c}' (needed: specimen, volume, {group})")
    if man.specimen.duplicated().any():
        raise ValueError("duplicate specimen names in the manifest")
    root = Path(out_dir); (root / "specimens").mkdir(parents=True, exist_ok=True)
    base = Path(manifest_csv).parent
    vols = [str(v) if Path(str(v)).is_absolute() or Path(str(v)).exists() else str(base / str(v)) for v in man.volume]
    # one noise filter for the whole study: the strongest that any scan needs
    if isinstance(cfg.denoise_sigma, str) and str(cfg.input).lower() != "segmentation":
        from . import ctseg
        sig = {}
        for k, (v, sp) in enumerate(zip(vols, man.specimen)):
            tick("noise", k, len(vols), str(sp))
            try:
                g = ctseg.load_grey(v, cfg)
                g, _ = ctseg.repair_slices(g, cfg)
                if not ctseg.looks_binary(g):
                    sig[str(sp)] = ctseg.auto_threshold(g, cfg)["denoise_sigma_vox"]
                del g
            except Exception as e:
                log.warning("specimen %s: noise level could not be read (%s)", sp, e)
        tick("noise", len(vols), len(vols), "")
        if sig:
            cfg.denoise_sigma = float(max(sig.values()))
            log.info("noise filter for all scans: sigma = %.1f voxels (needed per scan: %s)", cfg.denoise_sigma,
                     ", ".join(f"{k} {v:.1f}" for k, v in sig.items()))
    jobs_l, res = [], {}
    minor = lambda v: ".".join(str(v).split(".")[:2])
    for v, sp in zip(vols, man.specimen):
        od = root / "specimens" / str(sp)
        if resume and (od / "run.json").exists() and (od / "summary.csv").exists():
            old = json.loads((od / "run.json").read_text(encoding="utf-8"))
            same_device = not (str(cfg.device).lower() == "cpu" and (old.get("backend") or {}).get("backend", "cpu") != "cpu")
            ov = old.get("versions") or {}
            same_version = str(ov.get("analysis") or minor(ov.get("bonecanalnet", ""))) == ANALYSIS_VERSION    # results before 1.6 do not name it: 1.5.x = "1.5"
            # a full analysis also serves a study of the joint tunnels (if its label volumes were saved); the reverse is not true
            mode = str(getattr(cfg, "analysis", "full")).lower()
            old_mode = str(old["config"].get("analysis", "full")).lower()
            tunnels_only = mode == "tunnels"
            if not tunnels_only and old_mode in ("full", "joint_tunnels") and old_mode != mode:
                # the whole network and the joint tunnels give different tables under the same names: never in one folder
                raise ValueError(f"the output folder holds the results of `analysis: {old_mode}` (specimen {sp}); `analysis: {mode}` would overwrite them. "
                                 "Choose another output folder for this analysis.")
            enough = any((od / "labels").glob("*_compartments*.tif")) if tunnels_only else old_mode == mode
            if not enough:
                log.info("specimen %s: %s", sp, "analysed without label volumes - repeated for the joint tunnels" if tunnels_only
                         else f"analysed for the tunnel tables only - now analysed with `analysis: {mode}`")
            if enough and same_device and same_version and all(old["config"].get(k) == cfg.to_dict().get(k) for k in CO.STUDY_SETTINGS):
                res[str(sp)] = (str(sp), "ok", "analysis found - not repeated", ",".join(pd.read_csv(od / "summary.csv").bone.iloc[:-1]))
                continue
            if not same_version:
                log.info("specimen %s: analysed with BoneCanalNet %s - repeated with %s so that all specimens are computed alike",
                         sp, (old.get("versions") or {}).get("bonecanalnet", "?"), __version__)
        jobs_l.append((v, str(od), cfg.to_dict(), str(sp)))
    n_all = len(man)
    tick("specimens", len(res), n_all, "")
    workers = max(1, min(int(jobs), len(jobs_l) or 1))
    gpu_ids = []
    if jobs_l and str(cfg.device).lower() != "cpu":
        from . import gpu as G
        try:
            if gpus is None and cfg.gpu_id is not None:
                gpus = [cfg.gpu_id]
            gpu_ids = [g["id"] for g in G.select("all" if gpus is None else gpus)]
        except ValueError:
            raise
        except Exception as e:                        # the GPUs could not be listed: the workers use the default GPU
            log.warning("GPUs could not be listed (%s)", e)
        if gpu_ids:
            log.info("GPUs for this study: %s | %d specimen(s) at a time, each in a process of its own", ", ".join(gpu_ids), workers)
    cpu_n = os.cpu_count() or 1
    for k, j in enumerate(jobs_l):
        d = dict(j[2])
        if gpu_ids:
            d["gpu_id"] = None                        # the scheduler binds every worker to its GPU
        if workers > 1 and not d.get("threads"):
            d["threads"] = max(1, cpu_n // workers)   # the workers share the cores
        jobs_l[k] = (j[0], j[1], d, j[3])
    done = []

    def on_event(kind, info):
        if kind == "start":
            log.info("specimen %s: started%s", info["specimen"], "" if info.get("gpu") is None else f" on GPU {info['gpu']}")
        elif kind == "done":
            log.info("specimen %s: %s %s", info["specimen"], info["result"][1], info["result"][2])
            done.append(info["result"])
            tick("specimens", len(res) + len(done), n_all, info["specimen"])
        elif kind == "poll":
            label = " | ".join(f"{s}{'' if g is None else f' (GPU {g})'}: {step}" for s, (g, step) in info["running"].items())
            tick("specimens", len(res) + len(done), n_all, label)

    if jobs_l:
        PA.run_jobs(jobs_l, workers, gpu_ids, quiet=quiet, on_event=on_event)
    res.update({d[0]: d for d in done})
    man["output_dir"] = [str(root / "specimens" / str(sp)) for sp in man.specimen]
    man["status"] = [res[str(sp)][1] for sp in man.specimen]
    man["message"] = [res[str(sp)][2] for sp in man.specimen]
    man["bones"] = [res[str(sp)][3] for sp in man.specimen]
    used = []
    for sp in man.specimen:                               # where every specimen was computed
        try:
            b = json.loads((root / "specimens" / str(sp) / "run.json").read_text(encoding="utf-8")).get("backend") or {}
        except Exception:
            b = {}
        used.append({"specimen": str(sp), "device": b.get("gpu") or b.get("backend", ""), "gpu_share": b.get("gpu_share"),
                     "gpu_disabled": b.get("gpu_disabled")})
    man["device"] = [u["device"] for u in used]
    man["gpu_share"] = [u["gpu_share"] for u in used]
    mpath = root / "manifest_analysed.csv"
    man.to_csv(mpath, index=False)
    cfg.to_yaml(root / "config_used.yaml")
    for r in man.itertuples():
        log.info("specimen %s: %s%s", r.specimen, r.status, f" - {r.message}" if isinstance(r.message, str) and r.message else "")
    ok = man[man.status == "ok"]
    if ok[group].nunique() < 1 or len(ok) < 2:
        raise RuntimeError("fewer than two specimens were analysed successfully")
    levels = list(pd.unique(ok[group].astype(str)))
    if str(getattr(cfg, "analysis", "full")).lower() == "tunnels":
        # nothing of the whole network was measured: the description of the conditions and their comparison belong to
        # the tunnel analysis (tunnels.run_study), which the caller runs on this folder
        tick("statistics", 1, 1, "")
        return {"manifest": mpath, "describe": {}, "devices": used, "gpus": gpu_ids, "tunnels_only": True}
    do_compare = len(levels) == 2 or (ref is not None and other is not None)
    n_steps = len(levels) + int(do_compare)
    out = {"manifest": mpath, "describe": {}, "devices": used, "gpus": gpu_ids}
    for k, lv in enumerate(levels):
        tick("statistics", k, n_steps, f"condition {lv}")
        out["describe"].update(describe(mpath, root, group, [lv], allow_missing=allow_missing))
    if do_compare:
        tick("statistics", len(levels), n_steps, "comparison")
        try:
            out["compare"] = compare(mpath, root / "comparison", group, ref, other, margin_pct, allow_missing)
        except ValueError as e:                       # e.g. a single specimen in a condition
            out["compare_error"] = str(e)
            log.warning("no comparison: %s", e)
        tick("statistics", n_steps, n_steps, "")
    else:
        tick("statistics", n_steps, n_steps, "")
        log.warning("the comparison needs exactly two conditions (or --reference and --versus); found: %s", list(pd.unique(ok[group])))
    return out
