"""Figures and reports of the study-level analysis (``study.py``), written
for readers with a biology background: findings first, in plain sentences,
then figures, then the tables behind them."""
from __future__ import annotations

import html
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import cohort as CO, regions as RG, study as ST

C_REF, C_OTHER = "#257de0", "#f47230"
MAIN_REGIONAL = ["bone_fraction", "pore_diameter", "bone_thickness", "length_density"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import importlib
    importlib.import_module(".plots", __package__)       # applies the house style
    return plt


def _div_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bo", [C_REF, "#f7f7f7", C_OTHER])


def region_unit(desc, unit):
    return {"bone_fraction": "", "porosity": "", "pore_diameter": unit, "bone_thickness": unit,
            "length_density": f"{unit}/{unit}³", "junction_density": f"1/{unit}³"}[desc]


def _p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=115)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return str(path)


# ======================================================================= figures
def forest_figure(tests, ref, other, margin, path, metrics=None):
    plt = _plt()
    metrics = list(metrics or ST.PRIMARY)
    if tests is None or not len(tests):
        return None
    t = tests[tests.metric.isin(metrics)]
    bones = [b for b in pd.unique(t.bone)]
    bones = (["all"] if "all" in bones else []) + [b for b in bones if b != "all"]
    if not len(t):
        return None
    fig, axes = plt.subplots(1, len(bones), figsize=(5.2 * len(bones) + 2.2, 0.36 * len(metrics) + 1.8), layout="constrained", sharey=True, squeeze=False)
    order = [m for m in metrics if m in set(t.metric)][::-1]
    for ax, b in zip(axes[0], bones):
        d = t[t.bone == b].set_index("metric").reindex(order)
        y = np.arange(len(order))
        ax.axvspan(-margin, margin, color="#eeeeee", zorder=0)
        ax.axvline(0, color="#888", lw=0.8)
        for yi, (m, r) in zip(y, d.iterrows()):
            if not np.isfinite(r.get("diff_pct", np.nan)):
                continue
            sig = r.q_fdr < 0.05
            ax.plot([r.ci_lo_pct, r.ci_hi_pct], [yi, yi], color=C_OTHER if sig else "#9c9c9c", lw=2, solid_capstyle="round")
            ax.plot(r.diff_pct, yi, "o", ms=7, mfc=C_OTHER if sig else "white", mec=C_OTHER if sig else "#777", mew=1.5)
        lim = np.nanpercentile(np.abs(np.r_[d.ci_lo_pct.values, d.ci_hi_pct.values, margin * 1.5]), 100)
        lim = min(lim, 4 * max(np.nanmax(np.abs(d.diff_pct.values)), margin * 1.5))
        ax.set_xlim(-lim * 1.08, lim * 1.08)
        ax.set_yticks(y); ax.set_yticklabels([ST.PLAIN[m][0] for m in order])
        ax.set_title("whole specimen" if b == "all" else b, loc="left", fontweight="bold")
        ax.set_xlabel(f"difference, {other} relative to {ref} (%)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Differences between the conditions (dot = mean difference, line = 95 % confidence interval; filled orange = significant after "
                 f"correction; grey band = ±{margin:g} %)", x=0.01, ha="left", fontsize=10)
    return _save(fig, path)


def profile_figure(regions, group, levels, colors, reg_axial, unit, path, descs=MAIN_REGIONAL):
    """Mean and 95 % interval of regional descriptors against the distance from the joint.

    Only the stretch that every specimen covers with complete cross-sections is
    drawn.  With ``reg_axial`` (the slice-wise tests of a comparison) the
    distances at which the conditions differ are marked by a triangle above the
    panel and a vertical line through it: filled triangle and solid line =
    significant after correction for all slices of that bone and descriptor;
    open triangle and dotted line = p < 0.05 at that slice only."""
    from matplotlib.lines import Line2D
    plt = _plt()
    long = ST.region_values(regions, group, ["bone", "ax"])
    step = regions.groupby("ax")[["ax_lo", "ax_hi"]].first()
    bones = list(pd.unique(long.bone))
    fig, axes = plt.subplots(len(descs), len(bones), figsize=(5.6 * len(bones), 3.0 * len(descs) + 0.5), layout="constrained", squeeze=False, sharex="col")
    handles = []
    for j, bone in enumerate(bones):
        lb = long[long.bone == bone]
        spec = sorted(lb.specimen.unique())
        gm = dict(zip(lb.specimen, lb[group]))
        for i, d in enumerate(descs):
            ax = axes[i, j]
            M = ST._complete(lb, d, ["ax"], spec)
            if M.shape[1] == 0:
                ax.set_visible(False); continue
            x = np.array([0.5 * (step.ax_lo[a] + step.ax_hi[a]) for a in M.columns])
            sc = 100 if d in ("bone_fraction", "porosity") else 1
            for lv, col in zip(levels, colors):
                rows = [s for s in spec if gm[s] == lv]
                Y = M.loc[rows].values * sc
                m = Y.mean(0)
                ln, = ax.plot(x, m, color=col, lw=2, label=f"{lv} (n = {len(rows)})")
                if i == 0 and j == 0:
                    handles.append(ln)
                if len(rows) > 1:
                    from scipy import stats as sst
                    h = sst.t.ppf(0.975, len(rows) - 1) * Y.std(0, ddof=1) / np.sqrt(len(rows))
                    ax.fill_between(x, m - h, m + h, color=col, alpha=0.18, lw=0)
            if reg_axial is not None and len(reg_axial):
                r = reg_axial[(reg_axial.bone == bone) & (reg_axial.descriptor == d)].set_index("ax").reindex(M.columns)
                lo, top = ax.get_ylim()
                s1 = (r.p_fwe < 0.05).values; s2 = (r.p < 0.05).values & ~s1
                for xv in x[s1]:                                 # a line through the panel under every triangle
                    ax.plot([xv, xv], [lo, top], color="#191919", lw=0.9, alpha=0.55, zorder=1)
                for xv in x[s2]:
                    ax.plot([xv, xv], [lo, top], color="#191919", lw=0.8, alpha=0.45, ls=(0, (1, 2.5)), zorder=1)
                if s1.any():
                    ax.plot(x[s1], np.full(s1.sum(), top), "v", color="#191919", ms=7, clip_on=False, zorder=5)
                if s2.any():
                    ax.plot(x[s2], np.full(s2.sum(), top), "v", mfc="white", mec="#191919", ms=7, clip_on=False, zorder=5)
                ax.set_ylim(lo, top)
            u = "%" if sc == 100 else region_unit(d, unit)
            ax.set_ylabel(f"{RG.DESCRIPTORS[d][0]}" + (f" ({u})" if u else ""), fontsize=9)
            ax.set_title(bone if i == 0 else "", loc="left", fontweight="bold", pad=14)
            ax.set_xlabel(f"Distance from the joint end of the {bone} ({unit})", fontsize=9)
            ax.tick_params(labelbottom=True)
            ax.set_xlim(0, None)
    if reg_axial is not None and len(reg_axial):
        handles += [Line2D([], [], marker="v", ls="-", lw=0.9, color="#191919", ms=7,
                           label="conditions differ here: significant after correction\n(for all slices of this bone and descriptor)"),
                    Line2D([], [], marker="v", ls=(0, (1, 2.5)), lw=0.8, color="#191919", mfc="white", ms=7,
                           label="p < 0.05 at this slice only, before correction\n(an indication, not a finding)")]
    if handles:
        fig.legend(handles=handles, loc="outside upper center", ncol=min(len(handles), 4), frameon=False, fontsize=9)
    return _save(fig, path)


def unrolled_figure(tab, value, sector_names, step, unit, path, title, div=True, descs=MAIN_REGIONAL, sig=True):
    """Bone surface "unrolled": distance from the joint (down) x sector (across)."""
    plt = _plt()
    if tab is None or not len(tab):
        return None
    bones = list(pd.unique(tab.bone))
    descs = [d for d in descs if d in set(tab.descriptor)]
    ns = len(sector_names)
    fig, axes = plt.subplots(len(descs), len(bones), figsize=(0.62 * ns * len(bones) + 2.6, 2.9 * len(descs) + 0.6), layout="constrained", squeeze=False)
    for i, d in enumerate(descs):
        for j, b in enumerate(bones):
            ax = axes[i, j]
            t = tab[(tab.bone == b) & (tab.descriptor == d)]
            if not len(t):
                ax.set_visible(False); continue
            nax = int(t.ax.max()) + 1
            G = np.full((nax, ns), np.nan); S1 = np.zeros((nax, ns), bool); S2 = np.zeros((nax, ns), bool)
            sc = 100 if (not div and d in ("bone_fraction", "porosity")) else 1
            G[t.ax.astype(int), t.sector.astype(int)] = t[value].values * sc
            if sig and "p_fwe" in t:
                S1[t.ax.astype(int), t.sector.astype(int)] = (t.p_fwe < 0.05).values
                S2[t.ax.astype(int), t.sector.astype(int)] = (t.p < 0.05).values & ~(t.p_fwe < 0.05).values
            if div:
                lim = max(np.nanpercentile(np.abs(G), 98), 1e-9)
                im = ax.imshow(G, cmap=_div_cmap(), vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
            else:
                im = ax.imshow(G, cmap="Blues", aspect="auto", interpolation="nearest")
            for (r, c) in np.argwhere(S1):
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="#191919", lw=1.8))
            for (r, c) in np.argwhere(S2):
                ax.plot(c, r, ".", color="#191919", ms=4)
            ax.set_xticks(range(ns)); ax.set_xticklabels([s.replace("antero", "ant.-").replace("postero", "post.-") for s in sector_names], rotation=60, ha="right", fontsize=7.5)
            yt = np.arange(0, nax, max(1, nax // 6))
            ax.set_yticks(yt); ax.set_yticklabels([f"{k * step:g}" for k in yt], fontsize=8)
            ax.grid(False)
            if j == 0:
                ax.set_ylabel(f"distance from joint end ({unit})", fontsize=8.5)
            ax.set_title(f"{b}: {RG.DESCRIPTORS[d][0]}", fontsize=9, loc="left", fontweight="bold")
            cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
            cb.ax.tick_params(labelsize=7.5)
            cb.set_label("difference (%)" if div else ("%" if sc == 100 else region_unit(d, unit)), fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    return _save(fig, path)


def dots_figure(summary, group, levels, colors, path):
    plt = _plt()
    whole = CO._whole(summary)
    S = summary[summary.bone == whole]
    ms = [m for m in ST.PRIMARY if m in S.columns and S[m].notna().any()][:12]
    nc = 4
    nr = int(np.ceil(len(ms) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.5 * nr), layout="constrained", squeeze=False)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes.ravel(), ms):
        for k, (lv, col) in enumerate(zip(levels, colors)):
            v = S.loc[S[group] == lv, m].dropna().values
            ax.plot(k + rng.uniform(-0.09, 0.09, len(v)), v, "o", ms=6, mfc=col, mec="white", mew=0.8, alpha=0.9)
            if len(v):
                ax.plot([k - 0.22, k + 0.22], [v.mean()] * 2, color="#191919", lw=1.6)
        ax.set_xticks(range(len(levels))); ax.set_xticklabels(levels, fontsize=8.5)
        ax.set_xlim(-0.6, len(levels) - 0.4)
        ax.set_title(ST.PLAIN[m][0], fontsize=9, loc="left", fontweight="bold")
        ax.grid(axis="x", visible=False)
    for ax in axes.ravel()[len(ms):]:
        ax.set_visible(False)
    fig.suptitle("One dot per specimen (whole specimen); bar = mean", x=0.01, ha="left", fontsize=10)
    return _save(fig, path)


def corr_figure(corr, path):
    plt = _plt()
    if corr is None or not len(corr):
        return None
    lab = [ST.PLAIN[m][0] for m in corr.index]
    fig, ax = plt.subplots(figsize=(0.55 * len(lab) + 3.4, 0.5 * len(lab) + 2.6), layout="constrained")
    im = ax.imshow(corr.values, cmap=_div_cmap(), vmin=-1, vmax=1)
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab, fontsize=8)
    for i in range(len(lab)):
        for j in range(len(lab)):
            if np.isfinite(corr.values[i, j]):
                ax.text(j, i, f"{corr.values[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color="#191919")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman correlation between specimens")
    return _save(fig, path)


# ===================================================================== sentences
def _lc(label):
    """Label inside a sentence: first letter lower case, abbreviations kept."""
    return html.escape(label[:1].lower() + label[1:])


def _bone_word(b):
    return "whole specimen" if b == "all" else b


def _small_note(sig, margin):
    """Sentence for differences that are statistically clear but smaller than the margin."""
    small = sig[sig.verdict == "different, but within the margin"]
    if not len(small):
        return ""
    if len(small) == len(sig):
        return (f" {'This difference is' if len(sig) == 1 else 'All of these differences are'} smaller than the ±{margin:g} % margin: "
                "statistically clear, but small.")
    return (f" Smaller than the ±{margin:g} % margin (statistically clear, but small): " + ", ".join(_lc(x) for x in small.label) + ".")


def findings_compare(res, data, unit, sector_names, step):
    """Short list of findings: whole bones first, then where on the bone, strictest evidence first."""
    ref, other = html.escape(res["ref"]), html.escape(res["other"])
    t = res["tests"]
    out = []
    whole = CO._whole(data["summary"])
    sd = res.get("standard")
    if sd is not None and len(sd):
        for bone in pd.unique(sd.bone):
            pb = sd[sd.bone == bone]
            length = res["standard_slices"].get(bone, 0) * step
            sig = pb[pb.verdict.str.startswith("different")].assign(a=lambda d: d.hedges_g.abs()).sort_values("a", ascending=False)
            head = f"<b>{bone.capitalize()}, first {length:g} {unit} from the joint (the stretch every scan covers):</b> "
            if len(sig):
                out.append(head + f"{len(sig)} of {len(pb)} descriptors differ in {other} relative to {ref}: "
                           + "; ".join(f"{_lc(r.label)} {r.diff_pct:+.0f} % (95 % interval {r.ci_lo_pct:+.0f} to {r.ci_hi_pct:+.0f} %)" for r in sig.itertuples())
                           + ". Significant after correction for the number of descriptors." + _small_note(sig, res["margin_pct"]))
            else:
                big = pb.assign(a=lambda d: d.hedges_g.abs()).sort_values("a", ascending=False).head(2)
                out.append(head + "no descriptor differs between the conditions after correction. Largest differences: "
                           + "; ".join(f"{_lc(r.label)} {r.diff_pct:+.0f} % ({r.ci_lo_pct:+.0f} to {r.ci_hi_pct:+.0f} %)" for r in big.itertuples()) + ".")
            sim = pb[pb.verdict == "similar"]
            if len(sim):
                out.append(f"{bone.capitalize()}, same stretch: shown to be the same within ±{res['margin_pct']:g} %: " + ", ".join(_lc(x) for x in sim.label) + ".")
    if len(t):
        p = t[t.metric.isin(ST.PRIMARY)]
        bones = ([whole] if whole in set(p.bone) else []) + [b for b in pd.unique(p.bone) if b != whole]
        for bone in bones:
            pb = p[p.bone == bone]
            sig = pb[pb.verdict.str.startswith("different")].assign(a=lambda d: d.hedges_g.abs()).sort_values("a", ascending=False)
            name = "Whole specimen (as scanned)" if bone == "all" else bone.capitalize() + " (whole piece as scanned)"
            if len(sig):
                parts = [f"{_lc(r.label)} {r.diff_pct:+.0f} % (95 % interval {r.ci_lo_pct:+.0f} to {r.ci_hi_pct:+.0f} %)" for r in sig.head(4).itertuples()]
                out.append(f"<b>{name}:</b> {len(sig)} of {len(pb)} main descriptors differ in {other} relative to {ref}: " + "; ".join(parts) +
                           (f"; and {len(sig) - 4} more (see the <a href='#tables'>tables</a>)" if len(sig) > 4 else "") + ". All significant after correction for the number of descriptors."
                           + _small_note(sig, res["margin_pct"]))
            else:
                out.append(f"<b>{name}:</b> no main descriptor differs between the conditions after correction for the number of descriptors.")
        sim = p[(p.verdict == "similar") & (p.bone == whole)]
        if len(sim):
            out.append(f"<b>Shown to be the same</b> within ±{res['margin_pct']:g} % (whole specimen): " + ", ".join(_lc(x) for x in sorted(set(sim.label))) + ".")
        inc = p[(p.verdict == "inconclusive") & (p.bone == whole)]
        if len(inc):
            out.append(f"For {len(inc)} of {len(p[p.bone == whole])} whole-specimen descriptors neither a difference nor equality could be shown: "
                       "the data are compatible with both.")
    regional = res.get("regional") or {}
    strict, loose = [], []
    n_maps = sum(int(t.n_maps.iloc[0]) for t in regional.values() if len(t) and "n_maps" in t)
    for lv in ("axial", "axial_zone", "map_all", "map_zone"):
        cl = ST.significant_clusters(regional.get(lv), sector_names, unit)
        for r in cl.itertuples():
            where = f"{r.ax_from * step:g}–{(r.ax_to + 1) * step:g} {unit} from the joint end"
            if r.n_firm and (r.firm_from, r.firm_to) != (r.ax_from, r.ax_to):          # only part of the stretch holds over the whole analysis
                where += f" (firm at {r.firm_from * step:g}–{(r.firm_to + 1) * step:g} {unit}; the rest within its own map)"
            if "zone" in lv:
                where += f", {r.zone} zone"
            where += f", {r.sectors} sector{'s' if ',' in r.sectors else ''}" if lv.startswith("map") else ", all around the bone"
            txt = f"{_lc(r.label)} {r.direction} in the <b>{r.bone}</b>, {where} (mean difference {r.mean_diff_pct:+.0f} %)"
            (strict if r.min_p_global < 0.05 else loose).append((lv, txt))
    if strict:
        out.append(f"<b>Where the conditions differ</b> (in {other} relative to {ref}; significant after correction over the whole regional analysis: all regions, descriptors, bones and ways of dividing the bone):"
                   + _ul([x for _, x in strict]))
    if loose:
        show = [x for lv, x in loose if lv in ("axial", "map_all")] or [x for _, x in loose]
        out.append(f"<b>Further local differences that need confirmation</b> (significant among the regions of their own map, but not over the whole regional analysis. {n_maps} maps were tested, so about {max(1, round(0.05 * n_maps))} "
                   f"of them would show such a difference by chance alone):"
                   + _ul(show[:6]) + (f"and {len(show) - 6} more in the <a href='#tables'>tables</a>." if len(show) > 6 else ""))
    if regional and not strict and not loose:
        out.append("No single region differed between the conditions after correction for the number of regions tested.")
    tr = res.get("trend")
    if tr is not None and len(tr):
        tt = tr[(tr.p < 0.05) & tr.descriptor.isin(["bone_fraction", "bone_thickness"])]
        for bone, tb in tt.groupby("bone", sort=False):
            kr, ko = "near_minus_far_pct_" + res["ref"], "near_minus_far_pct_" + res["other"]
            parts = [f"{_lc(r['label'])} ({r[kr]:+.0f} % in {ref}, {r[ko]:+.0f} % in {other})" for _, r in tb.iterrows()]
            out.append(f"<b>Near the joint or everywhere?</b> In the {bone}, the contrast between the third nearest the joint and the farthest third differs between the conditions for "
                       + "; ".join(parts) + f" (p ≤ {tb.p.max():.3f}, not corrected). A difference in this contrast means the conditions do not differ uniformly along the bone.")
    return out


def cautions(res, data, level=None):
    g = data["group"]
    out = []
    if res is not None:
        if res["p_min"] > 0.05:
            out.append(f"With {res['n_ref']} and {res['n_other']} specimens, no permutation test can give p below {res['p_min']:.2f}. "
                       "Nothing can reach the usual 0.05 threshold with this sample size: read the effect sizes and intervals, and treat every result as preliminary.")
        elif res["p_min"] > 0.005:
            out.append(f"With {res['n_ref']} and {res['n_other']} specimens the smallest possible p-value is {res['p_min']:.3f}; "
                       "after correction for many descriptors only large, consistent differences can be significant.")
        sg = res.get("segmentation")
        if sg is not None and len(sg):
            r = sg[sg.quantity == "threshold_relative"]
            b = sg[sg.quantity == "mode_bone"]
            if len(b) and np.isfinite(b.p.iloc[0]) and b.p.iloc[0] < 0.1:
                out.append(f"The grey value of bone differs between the conditions ({b.diff_pct.iloc[0]:+.1f} %, p = {_p(b.p.iloc[0])}). This can reflect bone mineral density or "
                           "scanner settings. The threshold follows the bone peak of each scan, so differences in structure are not caused by it, but check that all scans used the same protocol.")
            if len(r) and np.isfinite(r.p.iloc[0]) and r.p.iloc[0] < 0.1:
                out.append("The position of the threshold between bone and its surroundings differs between the conditions - inspect the segmentation figures of a few specimens of each.")
    cov = (res or {}).get("coverage")
    if cov is not None and len(cov):
        step = float(res.get("step", 1.0))
        unit = data["summary"].unit.iloc[0] if "unit" in data["summary"] else "vox"
        parts = []
        for bone, d in cov.groupby("bone"):
            lo, hi = d.complete_slices.min() * step, d.complete_slices.max() * step
            if hi > 1.1 * lo:
                parts.append(f"{bone} {lo:g} to {hi:g} {unit}")
        if parts:
            out.append("The scans cover different lengths of the bones (" + "; ".join(parts) + " from the joint). Descriptors of the whole piece as scanned "
                       "(volumes, mean pore diameter, connectivity ...) therefore describe different stretches of bone in different specimens. "
                       "Use the results for the stretch that every scan covers, and the profiles and maps, which are anchored at the joint.")
    if len(data.get("snow_factors") or []) > 1:
        out.append("The pore-body network (SNOW2) was computed on different grids in different bones (reduction factors "
                   + ", ".join(f"x{k}" for k in data["snow_factors"]) + "). Its descriptors (coordination number, constriction ratio, pore and throat sizes) "
                   "depend on the grid, so they were left out of all comparisons. Set <code>snow_downsample</code> to one number and repeat the analysis to include them.")
    S = data["segmentation"]
    if level is not None:
        S = S[S[g] == level]
    if len(S) and "backend" in S and S.backend.nunique() > 1:
        out.append("Some specimens were computed on the GPU and others on the CPU (" + ", ".join(f"{k}: {v}" for k, v in S.backend.value_counts().items())
                   + "). Both compute the same quantities and agreed in the tests, up to rounding; one device for all specimens of a study removes the question.")
    if len(S) and (S.naming == "unverified").any():
        out.append("In " + ", ".join(S[S.naming == "unverified"].specimen) + " femur and tibia were named by size only (no fibula or patella found). Check the bone names in the specimen reports.")
    if len(S) and (S.naming == "landmarks disagree").any():
        out.append("In " + ", ".join(S[S.naming == "landmarks disagree"].specimen) + " the landmarks disagree about the bone names - check the specimen reports.")
    F = data["frames"]
    if len(F):
        if level is not None:
            F = F[F.specimen.isin(set(S.specimen))]
        q = F.frame_quality.astype(str)
        if not q.str.startswith("anat").all():
            bad = sorted(set(F[~q.str.startswith("anat")].specimen))
            out.append("Sectors around the bone are anatomical (anterior, lateral ...) only where the front of the knee (patella, or the bend of the knee) and its "
                       "outer side (fibula) were found. Not the case for: "
                       + ", ".join(bad[:12]) + (" ..." if len(bad) > 12 else "") + ". For these, sectors are counted from another reference and maps by sector are not comparable; "
                       "profiles along the bone are unaffected.")
        leak = F[F.envelope_growth.fillna(0) > 0.03]
        if len(leak):
            out.append("Leak warning (the enclosed pore space depends on the closing radius) for: " + ", ".join(sorted(set(leak.specimen + " " + leak.bone))) + ".")
    return out


def glossary():
    rows = "".join(f"<tr><td>{html.escape(v[0])}</td><td style='text-align:left;white-space:normal'>{html.escape(v[1])}</td><td><code>{html.escape(k)}</code></td></tr>"
                   for k, v in ST.PLAIN.items())
    return ("<table><thead><tr><th>Descriptor</th><th style='text-align:left'>What it tells you</th><th>Column in the tables</th></tr></thead><tbody>"
            + rows + "</tbody></table>")


def _ul(items):
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>" if items else "<p class='sub'>none</p>"


def _head(title, sub):
    from .report import CSS
    return [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS} li{{margin:5px 0}} "
            f".key{{background:#fff;border:1px solid #e3e3e3;border-left:4px solid {C_REF};padding:8px 16px;margin:10px 0}}</style></head><body><main>",
            f"<h1>{html.escape(title)}</h1><div class='sub'>{sub}</div>"]


def _fig(h, path, caption=None):
    from .report import _img
    if path:
        h.append(_img(path) + (f"<p class='sub'>{caption}</p>" if caption else ""))


def _tab(df, **kw):
    from .report import _table
    return _table(df, **kw)


# column of a table -> (header shown, explanation); "{ref}" / "{other}" stand for the two conditions
COLUMNS = {
    "bone": ("bone", "the bone; <i>all</i> = femur and tibia together"),
    "metric": ("descriptor (file name)", "name of the descriptor in the CSV files"),
    "label": ("descriptor", "what was measured (explained in the glossary)"),
    "specimen": ("specimen", "the scan"),
    "n": ("n", "number of specimens"),
    "n_ref": ("n ({ref})", "number of specimens in {ref}"),
    "n_other": ("n ({other})", "number of specimens in {other}"),
    "mean": ("mean", "mean of the specimens"),
    "sd": ("SD", "standard deviation between specimens"),
    "cv_pct": ("CV (%)", "coefficient of variation: SD in percent of the mean; how much specimens differ from each other"),
    "ci95_lo": ("95 % CI from", "lower end of the 95 % confidence interval of the mean"),
    "ci95_hi": ("95 % CI to", "upper end of the 95 % confidence interval of the mean"),
    "median": ("median", "middle value of the specimens"),
    "min": ("min", "smallest specimen value"),
    "max": ("max", "largest specimen value"),
    "diff_pct": ("difference (%)", "mean of {other} minus mean of {ref}, in percent of {ref}"),
    "ci_lo_pct": ("95 % CI from (%)", "lower end of the 95 % confidence interval of the difference (bootstrap)"),
    "ci_hi_pct": ("95 % CI to (%)", "upper end of that interval; an interval that does not contain 0 indicates a difference"),
    "hedges_g": ("effect size g", "difference divided by the spread between specimens (Hedges' g); about 0.2 small, 0.5 medium, 0.8 and more large"),
    "p": ("p", "permutation test; chance of a difference this large if the conditions did not differ"),
    "q_fdr": ("p after correction (q)", "p corrected for the number of descriptors of the bone (Benjamini-Hochberg); below 0.05 = different"),
    "p_equivalence": ("p equivalence", "equivalence test: chance of data this similar if the conditions differed by the margin or more"),
    "q_equivalence": ("equivalence after correction", "the same, corrected for the number of descriptors; below 0.05 = similar"),
    "verdict": ("verdict", "<i>different</i>; <i>different, but within the margin</i> (a real but small difference); <i>similar</i> (shown to be equal within the margin); or <i>inconclusive</i> (the data allow both)"),
    "p_fwe_global": ("p after correction, whole regional analysis", "p corrected for every region of every bone and descriptor, and for the several ways the bone was divided; below 0.05 = a firm finding"),
    "alpha_share": ("share", "share of the 5 % error rate given to this way of dividing the bone (one half for the slices along the bone, one sixth for each finer division)"),
    "n_levels": ("levels", "number of ways the bone was divided into regions (slices, slices by depth, maps, maps by depth), corrected together"),
    "slices_used": ("slices used", "number of slices along the bone that enter the value"),
    "t": ("t", "test statistic (Welch's t) of the region"),
    "p_fwe": ("p after correction", "p corrected for all regions of the same bone, descriptor and map (family-wise); below 0.05 = this region differs"),
    "p_fwe_all_maps": ("p after correction, all maps", "p corrected for all regions of all bones and descriptors at once (the strictest)"),
    "n_regions": ("regions in the map", "number of regions tested together"),
    "n_perm": ("relabelings", "number of relabelings of the specimens used by the permutation test"),
    "n_maps": ("maps", "number of maps (bones x descriptors) corrected together"),
    "ax": ("slice", "number of the slice along the bone, counted from the joint end (0 = at the joint)"),
    "sector": ("sector", "position around the bone"),
    "zone": ("depth zone", "outer = near the surface of the bone, inner = deeper"),
    "descriptor": ("descriptor (file name)", "name of the regional descriptor in the CSV files"),
    "mean_ref": ("mean ({ref})", "mean of the specimens of {ref}"),
    "mean_other": ("mean ({other})", "mean of the specimens of {other}"),
    "sd_ref": ("SD ({ref})", "standard deviation between the specimens of {ref}"),
    "sd_other": ("SD ({other})", "standard deviation between the specimens of {other}"),
    "bone_a": ("bone A", "first bone of the pair"), "bone_b": ("bone B", "second bone of the pair"),
    "mean_a": ("mean (A)", "mean of bone A"), "mean_b": ("mean (B)", "mean of bone B"),
    "mean_diff": ("B minus A", "mean difference within specimens"),
    "p_paired": ("p (paired)", "paired permutation test (signs of the within-specimen differences are flipped); not corrected for the number of descriptors"),
    "difference": ("difference of the contrasts", "contrast of {other} minus contrast of {ref}, in percentage points"),
    "length_used": ("length used", "stretch of bone, from the joint end, that enters the contrast"),
    "near_minus_far_pct": ("near minus far (%)", "mean of the third nearest the joint minus the mean of the farthest third, in percent of the overall mean"),
    "slope_rel_pct": ("slope (% per unit)", "change per unit of distance from the joint, in percent of the mean"),
    "scanned": ("scanned", "from the joint end to the last voxel of the bone"),
    "complete": ("complete", "from the joint end to the last full cross-section"),
    "used": ("used", "the stretch that every specimen covers completely"),
    "value": ("value", "value of the specimen"), "group_median": ("median of the condition", "median of all specimens of the condition"),
    "robust_z": ("robust z", "distance from the median in units of the typical deviation; beyond 3.5 is unusual"),
    "quantity": ("quantity", "property of the bone segmentation"),
    "input_kind": ("input", "ct = raw scan, segmentation = bone mask"),
    "threshold": ("threshold", "grey value that separates bone from the rest in this scan"),
    "threshold_relative": ("threshold position", "position of the threshold between the grey value next to bone (0) and bone (1)"),
    "mode_bone": ("grey value of bone", "most frequent grey value of bone"),
    "mode_adjacent": ("grey value next to bone", "most frequent grey value of the material next to bone (marrow, tissue or air)"),
    "separability": ("separability", "how well the two grey values are separated (1 = perfectly)"),
    "naming": ("how the bones were named", "landmarks used to tell femur from tibia"),
    "n_warnings": ("warnings", "number of warnings raised while this specimen was analysed; they are listed at the top of its report and in its log"),
    "report": ("report", "report of the specimen"), "log": ("log", "log file of the analysis of the specimen"),
}


def _labels(cols, ref="", other=""):
    out = {}
    for c in cols:
        k = c
        for pre, key, who in ((f"mean_{ref}", "mean_ref", ref), (f"mean_{other}", "mean_other", other), (f"sd_{ref}", "sd_ref", ref), (f"sd_{other}", "sd_other", other),
                              (f"near_minus_far_pct_{ref}", "near_minus_far_pct", ref), (f"near_minus_far_pct_{other}", "near_minus_far_pct", other)):
            if ref and c == pre:
                k = key
                if key == "near_minus_far_pct":
                    out[c] = f"near minus far (%), {who}"
        if k in COLUMNS and c not in out:
            out[c] = COLUMNS[k][0].format(ref=ref, other=other)
    return out


def _legend(cols, ref="", other="", skip=()):
    """One line per column of a table: what it holds."""
    items = []
    lab = _labels(cols, ref, other)
    for c in cols:
        k = c
        for pre, key in ((f"mean_{ref}", "mean_ref"), (f"mean_{other}", "mean_other"), (f"sd_{ref}", "sd_ref"), (f"sd_{other}", "sd_other"),
                         (f"near_minus_far_pct_{ref}", "near_minus_far_pct"), (f"near_minus_far_pct_{other}", "near_minus_far_pct")):
            if ref and c == pre:
                k = key
        if k in COLUMNS and c not in skip:
            items.append(f"<b>{html.escape(lab.get(c, c))}</b>: {COLUMNS[k][1].format(ref=html.escape(ref), other=html.escape(other))}")
    return "<p class='cols'><b>Columns.</b> " + "; ".join(items) + ".</p>" if items else ""


def _tabx(df, ref="", other="", maxrows=60, source=None, skip=()):
    """Table with readable headers and a legend of its columns."""
    if df is None or not len(df):
        return "<p class='sub'>not available</p>"
    return _tab(df, maxrows=maxrows, labels=_labels(df.columns, ref, other), source=source) + _legend(df.columns, ref, other, skip)


def link_corrections(page):
    """Every word "correction" / "corrected" of the text becomes a link to the
    section that says which correction was applied (id "method").  Pictures,
    tags and the method section itself are left alone."""
    cut = page.find("<h2 id='method'")
    body, tail = (page, "") if cut < 0 else (page[:cut], page[cut:])
    parts = re.split(r"(<img[^>]*>|<a\b.*?</a>|<code>.*?</code>|<[^>]+>)", body, flags=re.S)
    for i, t in enumerate(parts):
        if t and not t.startswith("<"):
            parts[i] = re.sub(r"\b(correction|corrected)\b", r"<a class='corr' href='#method' title='Which correction? See the section Method in brief'>\1</a>", t)
    return "".join(parts) + tail


def method_section(number, step, unit, ns, folder, compare=True):
    from .report import methods_link
    link = methods_link("4")
    txt = (f"<h2 id='method'>{number} · Method in brief</h2>"
           "<p>Bone was segmented in each scan with a threshold computed from that scan. Each bone was divided into regions by distance from its joint end "
           f"({step:g} {unit} slices), by {ns} sectors around its long axis and by depth below the surface. Only complete cross-sections that every "
           "specimen covers are used; the specimen is the unit of every test.</p>")
    if compare:
        txt += ("<p id='correction'><b>Tests and corrections.</b> Conditions are compared with permutation tests: the labels of the specimens are shuffled to see "
                "how large a difference arises by chance. Many things are tested, so a p-value alone would produce false findings. Three corrections are used, "
                "and the word <i>correction</i> in this report always refers to the one that belongs to the result at hand:</p><ul>"
                "<li><b>Descriptors of a bone</b> (the same stretch of every bone, and whole pieces as scanned): Benjamini–Hochberg correction over the "
                "descriptors of that bone (false-discovery rate; column <i>p after correction (q)</i>). <i>Different</i> means q &lt; 0.05. "
                "<i>Similar</i> means that an equivalence test (two one-sided Welch tests) shows the difference to be smaller than the stated margin, "
                "again after Benjamini–Hochberg correction, and with at least three specimens per condition. A descriptor can be both: "
                "<i>different, but within the margin</i> is a difference that is statistically clear and smaller than the margin. "
                "<i>Inconclusive</i> means that neither was shown.</li>"
                "<li><b>Slices along a bone</b> (section on differences along the bone): the largest test statistic over all slices of that bone and "
                "descriptor is compared with its distribution under shuffled labels (family-wise error; Westfall–Young, Nichols–Holmes). A filled triangle "
                "means that the slice differs after this correction.</li>"
                "<li><b>Regions of a map</b> (slice × sector, with or without depth zone): the same, over all regions of the map. "
                "The key findings call a local difference firm only if it also survives the correction over the whole regional analysis: first over "
                "every region of every bone and descriptor (largest statistic under shuffled labels), then for the several ways the bone was divided "
                "(Bonferroni with fixed shares of the 5 %: one half for the slices along the bone, which are the primary regional analysis, and one "
                "sixth each for slices by depth, maps, and maps by depth). The chance of one or more false firm findings in the whole "
                "regional analysis is then at most 5 %. Differences that pass only within their own map are listed as needing confirmation.</li></ul>"
                "<p>Effect sizes are Hedges' g; intervals of differences are bootstrap percentile intervals over specimens.</p>")
    else:
        txt += ("<p id='correction'><b>Tests.</b> Intervals are 95 % confidence intervals of the mean of the specimens. Bones of the same specimen are compared "
                "with a paired permutation test (the signs of the within-specimen differences are flipped); these p-values are not corrected for the "
                "number of descriptors and are indications. A <i>correction</i> for multiple tests is applied in the comparison of conditions, where it is explained.</p>")
    return txt + f"<p>Full description: {link}.</p>"


HOW_TO_READ = ("<details><summary>How to read the statistics</summary><ul>"
               "<li><b>Each specimen counts once.</b> A bone holds thousands of pores, but they are not independent; all tests compare specimens.</li>"
               "<li><b>p-value</b>: how often a difference this large would arise by chance if the conditions did not differ (permutation test: the condition labels are shuffled).</li>"
               "<li><b>p after correction</b>: the same after accounting for the number of descriptors (q, false-discovery rate) or of regions (family-wise) that were tested. Use these to call something a finding; the section <i>Method in brief</i> says which correction belongs to which result.</li>"
               "<li><b>Distance from the joint end</b>: every bone is measured from the end that faces the joint. The first slice holds only the cap of the bone (little tissue, mostly the dense plate under the cartilage), and its position depends on the outermost point of the bone, which erosions or new bone at the joint can shift. Read the first slice with caution.</li>"
               "<li><b>Effect size</b>: the difference divided by the spread between specimens. Around 0.8 is large; with few specimens it is imprecise.</li>"
               "<li><b>Confidence interval</b>: the range of differences compatible with the data. An interval that excludes 0 indicates a difference; a wide interval means the study cannot tell.</li>"
               "<!--compare-->"
               "<li><b>Similar</b>: shown to be equal within the stated margin (equivalence test). 'Not significant' alone does not mean equal.</li>"
               "<li><b>Statistically clear is not the same as large.</b> A small difference can be significant when specimens are very alike; compare the size "
               "of the difference (in percent) with what matters biologically.</li>"
               "<li><b>Firm and to be confirmed.</b> Local differences are called firm only if they survive the correction over the whole regional analysis; "
               "the others are leads for a follow-up study, not results.</li></ul></details>")
# the same without the lines that only concern a comparison of two conditions
HOW_TO_READ_ONE = HOW_TO_READ.split("<!--compare-->")[0] + "</ul></details>"


# ======================================================================= reports
def _sections():
    """Numbered section headings with anchors: h('Key findings', 'key') -> '<h2 id=key>1 · Key findings</h2>'."""
    state = {"n": 0}

    def h2(title, anchor=None):
        state["n"] += 1
        return f"<h2{f' id={chr(39)}{anchor}{chr(39)}' if anchor else ''}>{state['n']} · {title}</h2>"
    h2.next = lambda: state["n"] + 1
    return h2


def write_compare(out, data, res, figs, map_html):
    g, ref, other = data["group"], res["ref"], res["other"]
    unit = data["summary"].unit.iloc[0] if "unit" in data["summary"] else "vox"
    cfg = data["config"]
    ns = int(cfg.get("n_sectors", 8))
    step = float(res["step"])
    sec = _sections()
    h = _head(f"Comparison of conditions: {other} vs. {ref}",
              f"{res['n_ref']} specimens in {html.escape(ref)}, {res['n_other']} in {html.escape(other)} · grouping column “{html.escape(g)}” · lengths in {unit}"
              f" · all differences are {html.escape(other)} relative to {html.escape(ref)}")
    if str(data["config"].get("analysis", "full")).lower() == "joint_tunnels":
        from .pipeline import SCOPE_NOTE
        h.append(f"<div class='note'><b>Joint tunnels only.</b> {SCOPE_NOTE}</div>")
    h.append(sec("Key findings", "key") + "<div class='key'>" + _ul(findings_compare(res, data, unit, res["sector_names"], step)) + "</div>")
    ca = cautions(res, data)
    if ca:
        h.append("<div class='note'><b>Read with care</b>" + _ul(ca) + "</div>")
    h.append(HOW_TO_READ)
    if map_html:
        h.append(sec("Where on the bone? Interactive 3D map", "map3d") + f"<p>Open <a href='{Path(map_html).name}'><b>{Path(map_html).name}</b></a> (same folder): the bones in 3D, coloured by "
                 "the difference between the conditions, region by region. Choose the descriptor, restrict the view to statistically supported regions, and hover for the numbers.</p>")
    h.append(sec("Differences per bone", "bones"))
    forest_note = ("<p class='sub'>Each row is one descriptor. The dot is the difference between the conditions in percent of the reference, the bar its 95 % "
                   f"confidence interval. Filled orange: the conditions differ after correction. Open grey: no difference shown. The grey band is the margin of "
                   f"±{res['margin_pct']:g} % within which conditions count as similar.</p>")
    if figs.get("forest_standard"):
        lens = ", ".join(f"{b} {k * step:g} {unit}" for b, k in res["standard_slices"].items())
        h.append("<h3>The same stretch of bone in every specimen</h3><p>A scan ends where the field of view or the cut ends, so every specimen includes a different "
                 f"length of shaft. Here each bone is evaluated from its joint end up to the length that every scan covers completely ({lens}). "
                 "These values can be compared between specimens and are the main result per bone.</p>" + forest_note)
        _fig(h, figs.get("forest_standard"))
        h.append("<h3>Whole pieces as scanned</h3><p class='sub'>All descriptors, over whatever length each scan includes. Volumes, mean sizes and "
                 "connectivity depend on that length; see the scanned lengths in the <a href='#tables'>tables</a>.</p>")
    _fig(h, figs.get("forest"))
    if figs.get("dots"):
        h.append("<p class='sub'>Below: the value of every specimen (one dot each), by condition, for the main descriptors.</p>")
    _fig(h, figs.get("dots"))
    h.append(sec("Differences along the bone", "profiles") +
             "<p>Each curve is the mean of a condition at a given distance from the joint end of the bone (horizontal axis); the band is its 95 % confidence interval. "
             "Only the stretch that every scan covers with complete cross-sections is shown.</p>"
             "<p>A <b>triangle</b> above a panel, with a <b>vertical line</b> through the panel under it, marks a distance at which the conditions differ. "
             "<b>Filled triangle, solid line</b>: significant after correction for all slices of that bone and descriptor. "
             "<b>Open triangle, dotted line</b>: p &lt; 0.05 at that slice alone, before correction; with some twenty slices per curve about one such mark "
             "is expected by chance, so it is an indication and not a finding. The report shows many such panels; the <a href='#key'>key findings</a> "
             "say which of the filled triangles also hold when all of them are taken together.</p>")
    _fig(h, figs.get("profiles"))
    if len(res.get("trend", [])):
        h.append("<h3>Is the difference concentrated near the joint?</h3><p class='sub'>For each specimen the mean of the third of the bone nearest the joint minus the mean of the "
                 "farthest third, in percent of the overall mean (\"near minus far\"). The table compares this contrast between the conditions. "
                 "A small p means that the conditions do not differ uniformly along the bone. Not corrected for the number of rows.</p>"
                 + _tabx(res["trend"].drop(columns=["descriptor"]), ref, other, maxrows=60, source="trend_along_bone_tests.csv"))
    h.append(sec("Regional maps", "maps") + "<p>The surface of each bone unrolled: distance from the joint end downwards, position around the bone across. Colour = difference in percent "
             f"(orange: higher in {html.escape(other)}). A black frame marks regions significant after correction for all regions of the map; a dot marks p &lt; 0.05 before correction. "
             "A frame holds within its own map only: with many maps a few frames are expected by chance, and the <a href='#key'>key findings</a> say which "
             "local differences are firm.</p>")
    _fig(h, figs.get("unrolled"))
    _fig(h, figs.get("unrolled_outer"), "Outer zone only (cortical shell and subchondral bone).")
    _fig(h, figs.get("unrolled_inner"), "Inner zone only.")
    h.append(sec("Tables", "tables") + "<p class='sub'>Every table is also written as a CSV file in the folder of this report; the header of a column shows its name "
             "in that file when the mouse rests on it. A dash means \"not applicable\".</p>")
    if len(res.get("standard", [])):
        h.append("<h3>The same stretch of bone in every specimen</h3>"
                 + _tabx(res["standard"].drop(columns=["p_welch"]).sort_values(["bone", "p"]), ref, other, maxrows=60, source="standard_stretch_tests.csv"))
        cv = res["coverage"].assign(scanned=lambda d: d.slices * step, complete=lambda d: d.complete_slices * step, used=lambda d: d.slices_used * step)
        h.append(f"<h3>Scanned length of each bone ({unit} from the joint end)</h3>"
                 + _tabx(cv[["specimen", "bone", "scanned", "complete", "used"]].sort_values(["bone", "specimen"]), ref, other, maxrows=200, source="scanned_length.csv"))
    t = res["tests"]
    if len(t):
        show = t[t.metric.isin(ST.PRIMARY)].drop(columns=["p_welch"]).sort_values(["bone", "p"])
        h.append(f"<h3>Whole pieces as scanned: the {show.metric.nunique()} main descriptors</h3>" + _tabx(show, ref, other, maxrows=200, source="whole_bone_tests.csv"))
        h.append(f"<details><summary>All {t.metric.nunique()} descriptors (the main ones above and all others)</summary>"
                 "<p class='sub'>Additional column <i>p_welch</i>: Welch's t-test, for reference.</p>"
                 + _tabx(t.sort_values(["bone", "p"]), ref, other, maxrows=600, source="whole_bone_tests.csv", skip=set(show.columns)) + "</details>")
    for lv, title, src in (("map_all", "Regions significant after correction (full thickness)", "regional_tests_map_all.csv"),
                           ("map_zone", "Regions significant after correction (by depth zone)", "regional_tests_map_zone.csv"),
                           ("axial", "Slices along the bone significant after correction", "regional_tests_axial.csv")):
        r = (res.get("regional") or {}).get(lv)
        if r is not None and len(r):
            sg = r[r.p_fwe < 0.05].sort_values("p_fwe")
            h.append(f"<h3>{title}: {len(sg)} of {len(r)} tests</h3>" + (_tabx(sg.drop(columns=["level"]), ref, other, maxrows=120, source=src) if len(sg)
                                                                         else f"<p class='sub'>none (all tests are in <code>{src}</code>)</p>"))
    if len(res.get("segmentation", [])):
        h.append("<h3>Bone segmentation in the two conditions</h3>" + _tabx(res["segmentation"], ref, other) +
                 "<p class='sub'>Similar values mean that bone was defined in the same way in both conditions.</p>")
    if len(res.get("mixed", [])):
        h.append("<details><summary>Linear mixed models (bones within specimens, branches within specimens)</summary>" + _tab(res["mixed"], maxrows=200) + "</details>")
    h.append(sec("Glossary", "glossary") + glossary())
    h.append(method_section(sec.next(), step, unit, ns, out, compare=True) + "</main></body></html>")
    (Path(out) / "comparison_report.html").write_text(link_corrections("".join(h)), encoding="utf-8")


def findings_describe(d, level, unit):
    out = []
    de = d["descriptive"]
    whole = "all" if (de.bone == "all").any() else de.bone.iloc[0]
    w = de[(de.bone == whole) & de.metric.isin(["BV/TV", "Po.Dm_mean", "B.Th_mean", "largest_component_length_fraction", "orient_DA"])].set_index("metric")
    def val(m, pct=False):
        r = w.loc[m]
        f = (lambda v: f"{100 * v:.0f} %") if pct else (lambda v: f"{v:.3g}")
        return f"{f(r['mean'])} (95 % confidence interval {f(r.ci95_lo)} to {f(r.ci95_hi)})" if r.n > 1 else f(r["mean"])
    if "BV/TV" in w.index:
        out.append(f"On average, bone fills {val('BV/TV', True)} of the space enclosed by the bones; the rest is pore (marrow) space.")
    if "Po.Dm_mean" in w.index and "B.Th_mean" in w.index:
        out.append(f"Pores are on average {val('Po.Dm_mean')} {unit} wide and the bone between them {val('B.Th_mean')} {unit} thick.")
    if "largest_component_length_fraction" in w.index:
        out.append(f"{val('largest_component_length_fraction', True)} of the pore network belongs to one connected system.")
    if "orient_DA" in w.index:
        a = w.loc["orient_DA", "mean"]
        out.append(f"The pore channels are {'strongly aligned' if a > 0.5 else 'moderately aligned' if a > 0.25 else 'close to randomly oriented'} (anisotropy {a:.2f} on a scale from 0 to 1).")
    pb = d["paired_bones"]
    if len(pb):
        s = pb[pb.metric.isin(ST.PRIMARY) & (pb.p_paired < 0.05)].assign(r=lambda x: (x.mean_diff / x.mean_a).abs()).sort_values("r", ascending=False).head(3)
        for (ba, bb), ss in s.groupby(["bone_a", "bone_b"], sort=False):
            parts = [f"{_lc(r.label)} {abs(100 * r.mean_diff / r.mean_a):.0f} % {'higher' if r.mean_diff > 0 else 'lower'}" for r in ss.itertuples()]
            out.append(f"<b>Between bones:</b> compared with the {ba} of the same specimen, the {bb} has " + "; ".join(parts) +
                       f" (largest differences; paired tests, p ≤ {ss.p_paired.max():.3f}, not corrected; all in the table of that section).")
    tr = d["trend"]
    if len(tr):
        for bone, tb in tr[(tr.p < 0.05) & tr.descriptor.isin(["bone_fraction", "bone_thickness"])].groupby("bone", sort=False):
            parts = [f"{_lc(r.label)} is {abs(r.near_minus_far_pct):.0f} % {'higher' if r.near_minus_far_pct > 0 else 'lower'}" for r in tb.itertuples()]
            out.append(f"<b>Along the bone:</b> in the {bone}, near the joint " + ", ".join(parts) + f" than far from it (first vs. last third of the analysed "
                       f"{tb.length_used.max():g} {unit}; p ≤ {tb.p.max():.3f}).")
    de_p = de[(de.bone == whole) & de.metric.isin(ST.PRIMARY) & de.cv_pct.notna()]
    if len(de_p):
        hi = de_p.sort_values("cv_pct", ascending=False).head(2); lo = de_p.sort_values("cv_pct").head(2)
        out.append("Most variable between specimens: " + ", ".join(f"{r.label.lower()} (CV {r.cv_pct:.0f} %)" for r in hi.itertuples()) +
                   "; most constant: " + ", ".join(f"{r.label.lower()} (CV {r.cv_pct:.0f} %)" for r in lo.itertuples()) + ".")
    if len(d["outliers"]):
        o = d["outliers"]
        out.append("Specimens far from the others in at least one descriptor: " + ", ".join(sorted(set(o.specimen))) + ". See the table below before deciding anything about them.")
    return out


def _specimen_links(data, out, specimens):
    """specimen -> (link to its report, link to its log), relative to the folder of the report being written."""
    from .report import Html
    man = data["manifest"]
    links = {}
    for r in man[man.specimen.astype(str).isin(set(map(str, specimens)))].itertuples():
        d = Path(str(r.output_dir))
        try:
            rel = Path(os.path.relpath(d, Path(out))).as_posix()
        except ValueError:                                   # another drive (Windows)
            rel = d.resolve().as_uri()
        links[str(r.specimen)] = (Html(f"<a href='{html.escape(rel)}/report.html'>report</a>") if (d / "report.html").exists() else "–",
                                  Html(f"<a href='{html.escape(rel)}/run.log'>run.log</a>") if (d / "run.log").exists() else "–")
    return links


def write_describe(out, data, level, d, figs, map_html, step, sector_names):
    unit = data["summary"].unit.iloc[0] if "unit" in data["summary"] else "vox"
    sec = _sections()
    h = _head(f"Condition “{level}”: characterisation", f"{d['n']} specimens: {', '.join(d['specimens'])} · lengths in {unit}")
    if str(data["config"].get("analysis", "full")).lower() == "joint_tunnels":
        from .pipeline import SCOPE_NOTE
        h.append(f"<div class='note'><b>Joint tunnels only.</b> {SCOPE_NOTE}</div>")
    h.append(sec("Key findings", "key") + "<div class='key'>" + _ul(findings_describe(d, level, unit)) + "</div>")
    ca = cautions(None, data, level)
    if d["n"] < 5:
        ca.insert(0, f"Only {d['n']} specimens: intervals are wide, and relations between descriptors and unusual specimens cannot be assessed.")
    if ca:
        h.append("<div class='note'><b>Read with care</b>" + _ul(ca) + "</div>")
    h.append(HOW_TO_READ_ONE)
    if map_html:
        h.append(sec("Interactive 3D map", "map3d") + f"<p>Open <a href='{Path(map_html).name}'><b>{Path(map_html).name}</b></a>: the bones in 3D, coloured by the mean of each region "
                 "or by how much it varies between specimens.</p>")
    h.append(sec("Whole-bone descriptors", "bones"))
    if figs.get("dots"):
        h.append("<p class='sub'>The value of every specimen (one dot each) for the main descriptors.</p>")
    _fig(h, figs.get("dots"))
    de = d["descriptive"]
    # whole specimen first, then each bone; within a bone the main descriptors in the order of the glossary, then the others
    rank = {m: i for i, m in enumerate(ST.PRIMARY)}
    de = (de.assign(_b=(de.bone != "all").astype(int), _m=[rank.get(m, len(rank) + i) for i, m in enumerate(de.metric)])
            .sort_values(["_b", "bone", "_m"], kind="stable").drop(columns=["_b", "_m"]))
    main = de[de.metric.isin(ST.PRIMARY)]
    h.append(f"<h3>The {main.metric.nunique()} main descriptors</h3><p class='sub'>The descriptors that summarise a bone, each explained in the glossary. "
             "Values are for the whole piece of each bone as scanned.</p>" + _tabx(main, maxrows=200, source="descriptive_statistics.csv"))
    h.append(f"<details><summary>All {de.metric.nunique()} descriptors</summary><p class='sub'>The complete list, bone by bone: the {main.metric.nunique()} main descriptors of the table above "
             f"once more, followed by the {de.metric.nunique() - main.metric.nunique()} further ones (volumes and surfaces, counts, distribution measures, orientation classes, "
             "flow and network measures) for those who need them. Nothing in it contradicts the table above; it is the same statistics for more descriptors.</p>"
             + _tabx(de, maxrows=600, source="descriptive_statistics.csv", skip=set(main.columns)) + "</details>")
    if len(d.get("standard", [])):
        lens = ", ".join(f"{b} {k * step:g} {unit}" for b, k in d["standard_slices"].items())
        h.append(f"<h3>The same stretch of bone in every specimen</h3><p class='sub'>From the joint end up to the length that every scan of the study covers completely ({lens}). "
                 "Unlike the whole-piece values above, these do not depend on how much shaft a scan includes; use them to compare with other conditions.</p>"
                 + _tabx(d["standard"], maxrows=60, source="standard_stretch_statistics.csv"))
    h.append(sec("Structure along the bone", "profiles") + "<p>Mean of the condition at each distance from the joint end of the bone (horizontal axis); band = 95 % confidence "
             "interval. Only the stretch that every scan covers with complete cross-sections is shown.</p>")
    _fig(h, figs.get("profiles"))
    if len(d["trend"]):
        h.append("<h3>Near the joint vs. far from it</h3><p class='sub'>Mean of the third of the bone nearest the joint minus the mean of the farthest third.</p>"
                 + _tabx(d["trend"].drop(columns=["descriptor"]), maxrows=60, source="trend_along_bone.csv"))
    h.append(sec("Regional maps", "maps") + "<p>The surface of each bone unrolled: distance from the joint end downwards, position around the bone across; colour = mean of the condition.</p>")
    _fig(h, figs.get("unrolled"))
    if len(d["paired_bones"]):
        pb = d["paired_bones"]
        h.append(sec("Bones compared within specimens", "paired") + "<p class='sub'>Each specimen contributes the difference between its two bones.</p>"
                 + _tabx(pb[pb.metric.isin(ST.PRIMARY)].sort_values("p_paired"), maxrows=80, source="bones_compared.csv"))
    if figs.get("corr"):
        h.append(sec("Relations between descriptors", "corr") + "<p>Correlation across specimens (whole specimen). With few specimens these are indications only.</p>")
        _fig(h, figs.get("corr"))
    if len(d["outliers"]):
        h.append(sec("Unusual specimens", "outliers") + _tabx(d["outliers"], maxrows=80, source="unusual_specimens.csv"))
    S = data["segmentation"]; S = S[S[data["group"]] == level].copy()
    links = _specimen_links(data, out, S.specimen)
    S["report"] = [links.get(str(x), ("–", "–"))[0] for x in S.specimen]
    S["log"] = [links.get(str(x), ("–", "–"))[1] for x in S.specimen]
    cols = [c for c in ("specimen", "input_kind", "threshold", "threshold_relative", "mode_bone", "mode_adjacent", "separability", "naming", "n_warnings", "report", "log")
            if c in S.columns]
    h.append(sec("Specimens and segmentation", "specimens") +
             "<p class='sub'><b>Warnings</b> are the messages the program wrote while it analysed a specimen when something needed attention: for example bones that had to be "
             "separated by erosion, a slice of the stack that was replaced, a possible leak of the envelope, or bone names that could not be verified. "
             "They do not stop the analysis. The warnings of a specimen are listed in a yellow box at the top of its <b>report</b> and, with the time at which they "
             "occurred, in its <b>log</b> (lines marked WARNING); both are linked in the table. Read them before using a specimen with a count above 0.</p>"
             + _tabx(S[cols], maxrows=200))
    h.append(sec("Glossary", "glossary") + glossary())
    h.append(method_section(sec.next(), step, unit, int(data["config"].get("n_sectors", 8)), out, compare=False) + "</main></body></html>")
    (Path(out) / "condition_report.html").write_text(link_corrections("".join(h)), encoding="utf-8")
