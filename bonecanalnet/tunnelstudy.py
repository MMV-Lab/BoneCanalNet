"""Joint tunnels of a study: where they are, one report per condition, and the comparison by position.

``tunnels.run_study`` compares the conditions descriptor by descriptor (how many tunnels, how wide, how long).  This
module adds what the main analysis has for the whole pore network:

* a report for each condition (``condition_<name>/tunnel_condition_report.html``),
* the position of the tunnels in the joint region - along the bone (distance from the joint end) and around it
  (sector) - per specimen, per condition, and compared between two conditions,
* a 3D map of that comparison on the surface of one specimen (``tunnel_difference_map_3d.html``).

Positions are compared as *numbers of tunnels per specimen in a cell* of the joint region.  A cell is a band along
the bone (``N_AXIAL`` equal bands of the joint region), a sector around it, or both.  The specimen is the unit.  For
each cell the difference of the condition means is tested by permutation of the condition labels; the largest
statistic over the cells of a map gives the family-wise corrected p-value of that map (``p_fwe``), and
``p_fwe_all`` corrects in addition for the number of maps examined (Bonferroni).  With ten or twenty tunnels per
knee a cell holds a fraction of a tunnel on average: only a strong, consistent difference can be significant.
"""
from __future__ import annotations

import html as H
import json
import logging
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from .regions import sector_index, sector_labels

log = logging.getLogger("bonecanalnet")

N_AXIAL = 4                       # bands of the joint region along the bone
KINDS = {"tunnel": ("selected", "joint tunnels"), "window": ("window", "windows"), "blind": ("blind_tunnel", "blind tunnels")}
LEVELS = {"axial": "along the bone", "sector": "around the bone", "map": "along and around the bone"}
_COL = {"ref": "#257de0", "other": "#f47230"}


# ----------------------------------------------------------------------------- statistics
def cell_tests(X, other, n_perm=10000, seed=0):
    """Permutation test of the difference of means in every cell, corrected over the cells by the largest statistic.

    ``X``: specimens x cells (numbers of tunnels).  ``other``: bool per specimen (True = second condition).
    The statistic of a cell is the difference of the means divided by a scale that does not depend on the labels
    (the spread of the cell over all specimens, plus a floor), so every relabelling is treated alike.
    Returns (difference, p per cell, family-wise p per cell, number of relabellings, smallest possible p)."""
    X = np.asarray(X, float)
    other = np.asarray(other, bool)
    n, n1 = len(other), int(other.sum())
    n0 = n - n1
    c = 1.0 / max(n0, 1) + 1.0 / max(n1, 1)
    se = X.std(0, ddof=1) * np.sqrt(c) if n > 1 else np.zeros(X.shape[1])
    s0 = float(np.median(se[se > 0])) if (se > 0).any() else 1.0
    scale = np.sqrt(se ** 2 + s0 ** 2)
    tot = X.sum(0)

    def stat(sel):
        m1 = X[sel].sum(0) / n1
        return (m1 - (tot - m1 * n1) / n0) / scale
    obs = stat(other)
    if min(n0, n1) < 2 or X.shape[1] == 0:
        return obs * scale, np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan), 0, np.nan
    total = comb(n, n1)
    if total <= 20000:
        sets = [np.isin(np.arange(n), k) for k in combinations(range(n), n1)]
    else:
        rng = np.random.default_rng(seed)
        sets = [other] + [np.isin(np.arange(n), rng.choice(n, n1, replace=False)) for _ in range(int(n_perm) - 1)]
    T = np.abs(np.array([stat(s) for s in sets]))
    eps = 1e-9
    p = (T >= np.abs(obs) - eps).mean(0)
    p_fwe = (T.max(1)[:, None] >= np.abs(obs)[None, :] - eps).mean(0)
    flat = np.abs(obs) < eps                              # no difference at all: nothing to test
    p[flat], p_fwe[flat] = 1.0, 1.0
    return obs * scale, p, p_fwe, len(sets), (2.0 if n0 == n1 else 1.0) / total


# ----------------------------------------------------------------------------- positions
def _limits(res):
    """Length of the joint region per bone, in result units."""
    rl = res["infos"][0]["settings"]["region_length"]
    bones = [b for b in pd.unique(res["summary"].bone) if b != "all"]
    return {b: float(rl.get(b, rl.get("default", np.nan))) for b in bones if np.isfinite(rl.get(b, rl.get("default", np.nan)))}


def geometry(res):
    """Cells of the joint region: bands along the bone, sectors around it, and whether the sectors of the specimens
    can be compared (only if every bone frame is anatomical: front, back and sides were recognised)."""
    S = res["summary"]
    lim = _limits(res)
    ns = int(res.get("n_sectors", 8))
    geo = {}
    for b, L in lim.items():
        q = S.loc[S.bone == b, "frame_quality"].astype(str) if "frame_quality" in S else pd.Series([], dtype=str)
        anat = bool(len(q)) and bool(q.str.startswith("anat").all())
        geo[b] = {"limit": L, "edges": np.linspace(0.0, L, N_AXIAL + 1), "n_sectors": ns, "anatomical": anat,
                  "sector_names": sector_labels(ns, "anatomical" if anat else "relative")}
    return geo


def cell_counts(res, geo):
    """Number of counted entries per specimen, bone, kind and cell: {(bone, kind): array specimens x bands x sectors}."""
    T, S = res["tunnels"], res["summary"]
    specimens = list(pd.unique(S.specimen))
    idx = {s: i for i, s in enumerate(specimens)}
    out = {}
    for b, g in geo.items():
        for kind, (col, _) in KINDS.items():
            C = np.zeros((len(specimens), N_AXIAL, g["n_sectors"]))
            if len(T) and col in T:
                t = T[(T.bone == b) & T[col].fillna(False).astype(bool)]
                if len(t):
                    a = np.clip(np.searchsorted(g["edges"], t.joint_distance.to_numpy(float), side="right") - 1, 0, N_AXIAL - 1)
                    s = sector_index(t.sector_angle.to_numpy(float), g["n_sectors"])
                    np.add.at(C, (t.specimen.astype(str).map(idx).to_numpy(int), a, s), 1)
            out[(b, kind)] = C
    return specimens, out


def position_tests(res, geo, specimens, counts):
    """Per condition: mean number per specimen in every cell.  Between two conditions: the tests of ``cell_tests``."""
    S, g = res["summary"], res["group"]
    cond = S.drop_duplicates("specimen").set_index("specimen")[g].astype(str).reindex(specimens) if g in S else pd.Series("all", index=specimens)
    levels = list(pd.unique(cond))
    ref, other = res.get("ref"), res.get("other")
    rows, fams = [], 0
    for (b, kind), C in counts.items():
        ge = geo[b]
        views = {"axial": C.sum(2), "sector": C.sum(1), "map": C.reshape(len(specimens), -1)}
        for level, X in views.items():
            if level != "axial" and not ge["anatomical"]:
                continue                                   # sectors of different specimens are not the same places
            test = None
            if other is not None and (cond == ref).sum() >= 2 and (cond == other).sum() >= 2 and X.sum() > 0:
                use = cond.isin([ref, other]).to_numpy()
                d, p, pf, n_perm, pmin = cell_tests(X[use], (cond[use] == other).to_numpy(), seed=17)
                test = (d, p, pf, n_perm, pmin)
                fams += 1
            for k in range(X.shape[1]):
                ia, isec = (k, -1) if level == "axial" else (-1, k) if level == "sector" else divmod(k, ge["n_sectors"])
                r = {"bone": b, "kind": kind, "level": level, "cell": k,
                     "from": ge["edges"][ia] if ia >= 0 else 0.0, "to": ge["edges"][ia + 1] if ia >= 0 else ge["limit"],
                     "sector": ge["sector_names"][isec] if isec >= 0 else "all"}
                for lv in levels:
                    v = X[(cond == lv).to_numpy(), k]
                    r[f"mean_{lv}"] = float(v.mean()) if len(v) else np.nan
                    r[f"n_with_{lv}"] = int((v > 0).sum())
                    r[f"n_{lv}"] = int(len(v))
                if test is not None:
                    r.update(diff=float(test[0][k]), p=float(test[1][k]), p_fwe=float(test[2][k]), n_permutations=int(test[3]), p_min=float(test[4]))
                rows.append(r)
    tab = pd.DataFrame(rows)
    if len(tab) and "p_fwe" in tab:
        tab["n_maps"] = fams
        tab["p_fwe_all"] = np.minimum(1.0, tab.p_fwe * max(fams, 1))
    return tab


# ----------------------------------------------------------------------------- figures
def _unrolled(ax, M, ge, cmap, vmin, vmax, title, unit, marks=None, dots=None):
    """One map of the joint region: sectors across, distance from the joint end downwards."""
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", extent=[-0.5, ge["n_sectors"] - 0.5, ge["limit"], 0.0], interpolation="nearest")
    ax.set_xticks(range(ge["n_sectors"]))
    ax.set_xticklabels([n.replace("antero", "ant.-").replace("postero", "post.-") for n in ge["sector_names"]], rotation=40, ha="right", fontsize=7.5)
    ax.set_yticks(ge["edges"])
    ax.grid(False)
    ax.set_title(title, fontsize=9.5)
    for e in ge["edges"][1:-1]:
        ax.axhline(e, color="white", lw=0.8)
    for k in range(1, ge["n_sectors"]):
        ax.axvline(k - 0.5, color="white", lw=0.8)
    if marks is not None:
        for ia, isec in zip(*np.nonzero(marks)):
            ax.add_patch(__import__("matplotlib").patches.Rectangle((isec - 0.5, ge["edges"][ia]), 1, ge["edges"][ia + 1] - ge["edges"][ia], fill=False, ec="#111111", lw=2.0))
    if dots is not None and len(dots):
        w = 360.0 / ge["n_sectors"]
        x = ((dots.sector_angle.to_numpy(float) + w / 2) % 360.0) / w - 0.5
        ax.plot(x, dots.joint_distance, "o", ms=3.2, mfc="none", mec="#222222", mew=0.7, alpha=0.75)
    return im


def position_figure(res, geo, specimens, counts, tab, path, kind="tunnel", level_only=None):
    """Where the entries of one kind are: per condition (mean number per specimen in each cell, every opening as a
    ring) and, for two conditions, the difference (cells significant after correction are outlined)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches  # noqa: F401 - used by _unrolled
    import matplotlib.pyplot as plt
    from . import plots as PL, studyreport as SR
    S, g = res["summary"], res["group"]
    cond = S.drop_duplicates("specimen").set_index("specimen")[g].astype(str).reindex(specimens) if g in S else pd.Series("all", index=specimens)
    levels = [level_only] if level_only is not None else [l for l in (res.get("ref"), res.get("other")) if l is not None] or list(pd.unique(cond))
    diff = level_only is None and res.get("other") is not None
    bones = list(geo)
    unit = res["infos"][0]["unit"]
    ncol = len(levels) + int(diff)
    fig, axs = plt.subplots(len(bones), ncol, figsize=(4.3 * ncol + 0.6, 3.5 * len(bones)), squeeze=False, layout="constrained")
    T = res["tunnels"]
    col = KINDS[kind][0]
    for i, b in enumerate(bones):
        ge, C = geo[b], counts[(b, kind)]
        means = {lv: C[(cond == lv).to_numpy()].mean(0) if (cond == lv).any() else np.zeros(C.shape[1:]) for lv in levels}
        vmax = max(0.25, max(float(m.max()) for m in means.values()))
        for j, lv in enumerate(levels):
            d = T[(T.bone == b) & (T[g].astype(str) == lv) & T[col].fillna(False).astype(bool)] if len(T) and g in T else T[(T.bone == b) & T[col].fillna(False).astype(bool)] if len(T) else T
            im = _unrolled(axs[i, j], means[lv], ge, PL.SEQ, 0, vmax, f"{b}: {lv} (n = {int((cond == lv).sum())})", unit, dots=d)
            axs[i, j].set_ylabel(f"distance from the joint end ({unit})" if j == 0 else "")
        fig.colorbar(im, ax=axs[i, :len(levels)].tolist(), label=f"{KINDS[kind][1]} per specimen in the cell", shrink=0.85, pad=0.02)
        if diff:
            D = means[levels[1]] - means[levels[0]]
            marks = None
            if len(tab) and "p_fwe_all" in tab:
                q = tab[(tab.bone == b) & (tab.kind == kind) & (tab.level == "map")]
                if len(q):
                    marks = (q.p_fwe_all.to_numpy() < 0.05).reshape(D.shape)
            m = max(0.25, float(np.abs(D).max()))
            im2 = _unrolled(axs[i, -1], D, ge, SR._div_cmap(), -m, m, f"{b}: {levels[1]} minus {levels[0]}", unit, marks=marks)
            fig.colorbar(im2, ax=axs[i, -1], label="difference (per specimen)", shrink=0.85, pad=0.02)
    if not all(ge["anatomical"] for ge in geo.values()):
        fig.suptitle("The sides of the bones were not all recognised: \"sector 1\" is not the same side in every specimen. Read only the bands along the bone.", fontsize=8.5, color="#a33")
    return PL._save(fig, path)


def descriptor_figure(S, group, levels, info, path):
    """Every specimen as a dot, per bone, for the main descriptors (one or several conditions)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import plots as PL
    unit, au = info["unit"], info["area_unit"]
    metrics = [("n_tunnels", "joint tunnels\nper specimen"), ("tunnels_per_area", f"joint tunnels\nper {au}"), ("throat_diameter_median", f"narrowest width,\nmedian ({unit})"),
               ("length_median", f"length of the entry,\nmedian ({unit})"), ("n_windows", "windows\nper specimen"), ("n_blind_tunnels", "blind tunnels\nper specimen")]
    metrics = [m for m in metrics if m[0] in S]
    bones = [b for b in pd.unique(S.bone) if b != "all"]
    fig, axs = plt.subplots(1, len(metrics), figsize=(2.55 * len(metrics), 3.3), layout="constrained")
    rng = np.random.default_rng(0)
    w = 0.8 / max(len(levels), 1)
    for ax, (m, lab) in zip(np.atleast_1d(axs), metrics):
        for i, b in enumerate(bones):
            for k, lv in enumerate(levels):
                v = S[(S.bone == b) & (S[group].astype(str) == lv)][m].dropna() if group in S else S[S.bone == b][m].dropna()
                x0 = i + (k - (len(levels) - 1) / 2) * w
                c = PL.SERIES[k % len(PL.SERIES)]
                ax.plot(x0 + rng.uniform(-0.3 * w, 0.3 * w, len(v)), v, "o", ms=5, color=c, alpha=0.8, mec="white", mew=0.5, label=lv if i == 0 else None)
                if len(v):
                    ax.plot([x0 - 0.36 * w, x0 + 0.36 * w], [v.mean()] * 2, color=c, lw=2)
        ax.set_xticks(range(len(bones))); ax.set_xticklabels(bones)
        ax.set_title(lab, fontsize=9); ax.set_ylim(0, None); ax.set_xlim(-0.6, len(bones) - 0.4)
    if len(levels) > 1:
        np.atleast_1d(axs)[0].legend(fontsize=8, frameon=False)
    return PL._save(fig, path)


# ----------------------------------------------------------------------------- 3D map
def difference_scene(res, geo, specimens, counts, tab, path):
    """The joint region of one specimen in 3D, coloured by the difference between the conditions in the number of
    tunnels per specimen (or, for one condition, by that number), with every opening of every specimen placed on it
    by its distance from the joint end and its position around the bone."""
    import plotly.graph_objects as go
    from scipy.spatial import cKDTree
    from . import studyreport as SR
    S, g, T = res["summary"], res["group"], res["tunnels"]
    cond = S.drop_duplicates("specimen").set_index("specimen")[g].astype(str).reindex(specimens) if g in S else pd.Series("all", index=specimens)
    ref, other = res.get("ref"), res.get("other")
    levels = [l for l in (ref, other) if l is not None]
    two = other is not None
    unit = res["infos"][0]["unit"]
    # the specimen whose joint surface is closest to the median: the stage for all the others
    A = S[S.bone == "all"].set_index("specimen").region_area.astype(float)
    pool = A[[s for s in A.index if cond.get(s) == ref]] if ref in set(cond) else A
    stage = str((pool - A.median()).abs().idxmin())
    folder = Path(res["folders"][stage])
    kinds = [k for k in KINDS if any(counts[(b, k)].sum() > 0 for b in geo)] or ["tunnel"]
    fig = go.Figure()
    tags, box = [], []                                     # kind of every trace ('' = always shown); vertices of the joint regions
    cmap = SR._div_cmap()
    div = [[i / 10, "rgb(%d,%d,%d)" % tuple(int(255 * c) for c in cmap(i / 10)[:3])] for i in range(11)]
    seq = [[0.0, "#eef5fe"], [0.4, "#84b9f3"], [1.0, "#0e3d7e"]]
    f32 = np.float32
    for b, ge in geo.items():
        f = folder / "network" / f"{b}_surface_regions.npz"
        if not f.exists():
            continue
        sf = np.load(f)
        V, F, jd, ang = np.asarray(sf["verts"], float), np.asarray(sf["faces"]), np.asarray(sf["joint_distance"], float), np.asarray(sf["sector_angle"], float)
        inreg = jd <= ge["limit"]
        keep = inreg[F].all(1)
        Fo = F[~keep]                                      # the rest of the bone, in grey (not under the coloured region)
        fig.add_trace(go.Mesh3d(x=V[:, 0].astype(f32), y=V[:, 2].astype(f32), z=V[:, 1].astype(f32), i=Fo[:, 0], j=Fo[:, 1], k=Fo[:, 2], color="#d9d9d9", opacity=0.45,
                                name=f"{b}: bone surface of specimen {stage} (outside the joint region)", showlegend=True, hoverinfo="skip"))
        tags.append("")
        box.append(V[np.unique(F[keep])] if keep.any() else V)
        new = -np.ones(len(V), int); used = np.unique(F[keep]); new[used] = np.arange(len(used))
        Vr, Fr = V[used], new[F[keep]]
        ia = np.clip(np.searchsorted(ge["edges"], jd[used], side="right") - 1, 0, N_AXIAL - 1)
        isec = sector_index(ang[used], ge["n_sectors"])
        rad = np.radians(ang[used])
        tree = cKDTree(np.c_[jd[used] / ge["limit"], 0.6 * np.cos(rad), 0.6 * np.sin(rad)])
        for kind in kinds:
            C = counts[(b, kind)]
            means = {lv: C[(cond == lv).to_numpy()].mean(0) for lv in levels} if levels else {"all": C.mean(0)}
            if two:
                M = means[other] - means[ref]
                if not ge["anatomical"]:
                    M = np.repeat(M.mean(1, keepdims=True), M.shape[1], 1)       # only the bands along the bone are comparable
                m = max(0.25, float(np.abs(M).max()))
                style = dict(colorscale=div, cmin=-m, cmax=m, colorbar=dict(title=f"{KINDS[kind][1]} per specimen:<br>{other} minus {ref}", len=0.5, x=1.0))
            else:
                M = next(iter(means.values()))
                style = dict(colorscale=seq, cmin=0, cmax=max(0.25, float(M.max())), colorbar=dict(title=f"{KINDS[kind][1]}<br>per specimen", len=0.5, x=1.0))
            val = M[ia, isec]
            txt = [f"{b} · {ge['edges'][a]:.0f}–{ge['edges'][a + 1]:.0f} {unit} from the joint end · {ge['sector_names'][s]}<br>"
                   + " · ".join(f"{lv}: {means[lv][a, s]:.2f}" for lv in means) + " per specimen" for a, s in zip(ia, isec)]
            fig.add_trace(go.Mesh3d(x=Vr[:, 0].astype(f32), y=Vr[:, 2].astype(f32), z=Vr[:, 1].astype(f32), i=Fr[:, 0], j=Fr[:, 1], k=Fr[:, 2], intensity=val.astype(f32),
                                    showscale=b == list(geo)[0], flatshading=True, opacity=1.0, text=txt, hovertemplate="%{text}<extra></extra>",
                                    name=f"{b}: joint region, {KINDS[kind][1]}", showlegend=False, visible=kind == kinds[0], **style))
            tags.append(kind)
            t = T[(T.bone == b) & T[KINDS[kind][0]].fillna(False).astype(bool)] if len(T) else T
            for k, lv in enumerate(levels or ["all"]):
                d = t[t[g].astype(str) == lv] if levels and g in t else t
                if not len(d):
                    continue
                a_ = np.radians(d.sector_angle.to_numpy(float))
                _, j = tree.query(np.c_[d.joint_distance.to_numpy(float) / ge["limit"], 0.6 * np.cos(a_), 0.6 * np.sin(a_)])
                P = Vr[j]
                hover = [f"{KINDS[kind][1][:-1]} {r.tunnel} of specimen {r.specimen} ({lv})<br>{r.joint_distance:.0f} {unit} from the joint end, {r.sector}" for r in d.itertuples()]
                fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 2], z=P[:, 1], mode="markers", hovertext=hover, hoverinfo="text", visible=kind == kinds[0],
                                           marker=dict(size=4, color=list(_COL.values())[k % 2], symbol="circle" if k == 0 else "diamond", line=dict(width=1, color="#222222")),
                                           name=f"{b}: {KINDS[kind][1]} of {lv} ({len(d)} in {int((cond == lv).sum()) if levels else len(specimens)} specimens)"))
                tags.append(kind)
    from .tunnels import WHOLE_VIEW, zoom_view
    buttons = [dict(label=KINDS[k][1].capitalize(), method="update", args=[{"visible": [t in ("", k) for t in tags]}]) for k in kinds]
    menus = [dict(type="buttons", direction="right", x=0.0, y=1.0, xanchor="left", yanchor="bottom", buttons=buttons, showactive=True, active=0)] if len(kinds) > 1 else []
    joint = None
    if box:
        P = np.vstack(box)
        joint = zoom_view(P.min(0), P.max(0))
        menus.append(dict(type="buttons", direction="right", x=0.42, y=1.0, xanchor="left", yanchor="bottom", showactive=True, active=0,
                          buttons=[dict(label="View: the joint", method="relayout", args=[joint]), dict(label="Whole bones", method="relayout", args=[WHOLE_VIEW])]))
    title = (f"Joint tunnels: {other} minus {ref}" if two else "Joint tunnels of " + (levels[0] if levels else "the study"))
    fig.update_layout(template="plotly_white", margin=dict(l=0, r=0, t=90, b=0), height=880,
                      title=dict(text=f"{H.escape(title)}<br><sup>Joint region of each bone, drawn on specimen {H.escape(stage)}. Colour: "
                                      + ("difference in the number per specimen in each cell (orange: more in " + H.escape(str(other)) + ", blue: fewer). " if two else "mean number per specimen in each cell. ")
                                      + "Dots: every opening of every specimen, placed by its distance from the joint end and its side of the bone "
                                        "(not its exact place: the bones differ in shape).</sup>", font=dict(size=14), y=0.985, yanchor="top"),
                      scene=dict(aspectmode="data", camera=dict(eye=dict(x=0.3, y=-2.0, z=1.0)),
                                 xaxis=dict(title=f"axis 0 / z ({unit})"), yaxis=dict(title=f"axis 2 / x ({unit})"), zaxis=dict(title=f"axis 1 / y ({unit})")),
                      legend=dict(x=0.0, y=0.9, bgcolor="rgba(255,255,255,0.75)", font=dict(size=11)),
                      updatemenus=menus)
    if joint is not None:                                  # open on the joint
        fig.update_layout(scene=dict(xaxis=dict(range=joint["scene.xaxis.range"], autorange=False), yaxis=dict(range=joint["scene.yaxis.range"], autorange=False),
                                     zaxis=dict(range=joint["scene.zaxis.range"], autorange=False), aspectmode="manual", aspectratio=joint["scene.aspectratio"],
                                     camera=joint["scene.camera"]))
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    return str(path)


# ----------------------------------------------------------------------------- report of one condition
def _stat_table(S, bones, cols, labels):
    rows = []
    for b in bones:
        for c in cols:
            if c not in S:
                continue
            v = S.loc[S.bone == b, c].astype(float).dropna()
            rows.append({"bone": b, "descriptor": labels.get(c, c), "specimens with a value": int(len(v)), "mean": v.mean() if len(v) else np.nan,
                         "SD": v.std(ddof=1) if len(v) > 1 else np.nan, "smallest": v.min() if len(v) else np.nan, "largest": v.max() if len(v) else np.nan})
    return pd.DataFrame(rows)


def condition_report(res, geo, specimens, counts, tab, level, out):
    """Report of the joint tunnels of one condition."""
    from . import report as R
    out = Path(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    S, g, info = res["summary"], res["group"], res["infos"][0]
    unit, au = info["unit"], info["area_unit"]
    Sc = S[S[g].astype(str) == level] if g in S else S
    names = list(pd.unique(Sc.specimen))
    n = len(names)
    bones = list(geo)
    st = info["settings"]
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Joint tunnels: {H.escape(level)}</title><style>{R.CSS} li{{margin:5px 0}} "
         ".key{background:#fff;border:1px solid #e3e3e3;border-left:4px solid #257de0;padding:8px 16px;margin:10px 0}</style></head><body><main>",
         f"<h1>Joint tunnels of condition “{H.escape(level)}”</h1><div class='sub'>{n} specimens: {H.escape(', '.join(map(str, names)))} · channels that enter a bone through "
         f"its surface at the joint · lengths in {unit} · each specimen counts once</div>"]
    items = []
    for b in bones + (["all"] if len(bones) > 1 else []):
        d = Sc[Sc.bone == b]
        if not len(d):
            continue
        name = "Both bones together" if b == "all" else b.capitalize()
        has = int((d.n_tunnels > 0).sum())
        txt = (f"<b>{name}:</b> {d.n_tunnels.mean():.1f} joint tunnels per specimen (from {int(d.n_tunnels.min())} to {int(d.n_tunnels.max())}; at least one in {has} of {n} specimens), "
               f"{d.tunnels_per_area.mean():.2f} per {au} of joint surface.")
        w = d.throat_diameter_median.dropna()
        if len(w):
            txt += (f" A typical tunnel is {w.mean():.0f} {unit} wide at its narrowest point and {d.length_median.dropna().mean():.0f} {unit} long "
                    f"(mean over {len(w)} specimens of the median of their tunnels).")
        items.append(txt)
        extra = [f"{d.n_windows.mean():.1f} windows per specimen (holes through a wall thinner than the hole is wide)"]
        if st.get("include_blind", True) and "n_blind_tunnels" in d:
            extra.append(f"{d.n_blind_tunnels.mean():.1f} blind tunnels per specimen (channels that end in bone)")
        items.append(f"{name}: " + "; ".join(extra) + ".")
    h.append("<h2>1 · Key findings</h2><div class='key'><ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul></div>")
    care = [f"The numbers are means over {n} specimens. With fewer than about five, read them as a description of these specimens, not of the condition." if n < 5 else
            f"The numbers are means over {n} specimens; the spread between specimens is in the table below.",
            "A count of tunnels depends on where the joint region ends and on what the scan resolves (a tunnel needs about three voxels across). The specimen table gives "
            "the count for a region 20 % shorter and longer.",
            "A specimen without a tunnel has no tunnel width or length: it is left out of those means (column “specimens with a value”)."]
    if not all(ge["anatomical"] for ge in geo.values()):
        care.append("In at least one specimen the sides of a bone (front, back, inner, outer) were not recognised. The map by side is then not reliable; the bands along the bone are.")
    h.append("<h3>Read with care</h3><ul>" + "".join(f"<li>{H.escape(c)}</li>" for c in care) + "</ul>")
    fig = descriptor_figure(Sc, g, [level] if g in Sc else [], info, out / "figures" / "tunnel_descriptors.png")
    h.append("<h2>2 · Every specimen</h2><p class='sub'>One dot per specimen; the line is the mean.</p>" + R._img(fig))
    cols = ["n_tunnels", "tunnels_per_area", "throat_diameter_median", "mean_diameter_median", "length_median", "volume_total", "n_windows", "window_diameter_mean",
            "n_blind_tunnels", "blind_diameter_median", "blind_length_median", "n_tunnels_all", "perforated_fraction", "region_area"]
    labels = {"n_tunnels": "joint tunnels", "tunnels_per_area": f"joint tunnels per {au}", "throat_diameter_median": f"narrowest width, median of the specimen ({unit})",
              "mean_diameter_median": f"mean width, median of the specimen ({unit})", "length_median": f"length of the entry, median of the specimen ({unit})",
              "volume_total": f"volume of all tunnel entries ({unit}³)", "n_windows": "windows", "window_diameter_mean": f"window width ({unit})",
              "n_blind_tunnels": "blind tunnels", "blind_diameter_median": f"blind tunnels: width ({unit})", "blind_length_median": f"blind tunnels: depth ({unit})",
              "n_tunnels_all": "tunnels, through and blind", "perforated_fraction": "perforated share of the joint surface (per mille)", "region_area": f"joint surface ({au})"}
    stt = _stat_table(Sc, bones + (["all"] if len(bones) > 1 else []), cols, labels)
    stt.to_csv(out / "tunnel_condition_summary.csv", index=False)
    h.append("<h2>3 · The condition in numbers</h2>" + R._table(stt, maxrows=200, source="tunnel_condition_summary.csv"))
    sec = 4
    for kind in [k for k in KINDS if any(counts[(b, k)].sum() > 0 for b in geo)]:
        fig = position_figure(res, geo, specimens, counts, tab, out / "figures" / f"where_{kind}.png", kind=kind, level_only=level)
        h.append(f"<h2>{sec} · Where the {KINDS[kind][1]} are</h2><p class='sub'>The joint region of each bone, unrolled: the sides of the bone from left to right, the distance from the joint "
                 f"end downwards. Colour: mean number of {KINDS[kind][1]} per specimen in each cell. Rings: every one of them, of all {n} specimens.</p>" + R._img(fig))
        sec += 1
    if (out / "tunnel_map_3d.html").exists():
        h.append(f"<p>In 3D: <a href='tunnel_map_3d.html'><b>tunnel_map_3d.html</b></a> (the joint region on the bone of one specimen, with the openings of all specimens).</p>")
    show = ["specimen", "bone", "n_tunnels", "n_windows", "n_blind_tunnels", "tunnels_per_area", "throat_diameter_median", "length_median", "n_tunnels_region_minus_20pct", "n_tunnels_region_plus_20pct"]
    tl = {"n_tunnels": "joint tunnels", "n_windows": "windows", "n_blind_tunnels": "blind tunnels", "tunnels_per_area": f"tunnels per {au}", "throat_diameter_median": "narrowest width, median",
          "length_median": "length, median", "n_tunnels_region_minus_20pct": "count, region 20 % shorter", "n_tunnels_region_plus_20pct": "count, region 20 % longer"}
    links = []
    for s in names:
        f = Path(res["folders"][s]) / "joint_tunnels"
        rel = Path(__import__("os").path.relpath(f, out)).as_posix()
        links.append(f"<li><b>{H.escape(str(s))}</b>: <a href='{rel}/tunnel_report.html'>tunnel report</a> · <a href='{rel}/tunnels_3d.html'>3D view</a></li>")
    h.append(f"<h2>{sec} · The specimens</h2>" + R._table(Sc[[c for c in show if c in Sc]].sort_values(["bone", "specimen"]), labels=tl, maxrows=400, source="../specimen_summary.csv")
             + "<ul>" + "".join(links) + "</ul>")
    rl = ", ".join(f"{k}: {v:.0f} {unit}" for k, v in st["region_length"].items())
    h.append(f"<h2>{sec + 1} · Method in brief</h2><p>The joint region of a bone is its surface up to a set distance from its joint end ({H.escape(rl)}). From every opening of the pore space "
             "in that region the pore space is followed inward; the entry of a tunnel is the stretch from the surface to where the channel opens into a wider space. Tunnels are at least "
             f"as long as wide and at least {st['min_diameter']:.0f} {unit} wide; shorter ones are windows; channels that end in bone are blind tunnels. For the maps the joint region is divided into "
             f"{N_AXIAL} bands along the bone and {next(iter(geo.values()))['n_sectors'] if geo else 8} sectors around it. Full description: " + R.methods_link("9") + ", section 9.</p></main></body></html>")
    (out / "tunnel_condition_report.html").write_text("\n".join(h), encoding="utf-8")
    return str(out / "tunnel_condition_report.html")


# ----------------------------------------------------------------------------- all of it
def folder_name(level):
    return "condition_" + "".join(c if c.isalnum() else "_" for c in str(level))


def run(res):
    """Positions, reports per condition and 3D maps for a finished ``tunnels.run_study`` result (``res`` is extended)."""
    out, S, g = Path(res["out"]), res["summary"], res["group"]
    geo = geometry(res)
    if not geo:
        return res
    specimens, counts = cell_counts(res, geo)
    tab = position_tests(res, geo, specimens, counts)
    tab.to_csv(out / "tunnel_position_tests.csv", index=False)
    res.update(geometry=geo, positions=tab, position_specimens=specimens, position_counts=counts, condition_reports={})
    (out / "figures").mkdir(exist_ok=True)
    figs = {}
    for kind in [k for k in KINDS if any(counts[(b, k)].sum() > 0 for b in geo)]:
        try:
            figs[kind] = position_figure(res, geo, specimens, counts, tab, out / "figures" / f"where_{kind}.png", kind=kind)
        except Exception as e:
            log.exception("joint tunnels: position figure failed: %s", e)
    res["position_figures"] = figs
    try:
        res["map_3d"] = difference_scene(res, geo, specimens, counts, tab, out / ("tunnel_difference_map_3d.html" if res.get("other") is not None else "tunnel_map_3d.html"))
    except Exception as e:
        log.exception("joint tunnels: 3D map failed: %s", e)
    levels = list(pd.unique(S[g].astype(str))) if g in S else []
    for lv in levels:
        d = out / folder_name(lv)
        d.mkdir(exist_ok=True)
        try:
            one = dict(res, ref=lv, other=None)
            difference_scene(one, geo, specimens, counts, tab, d / "tunnel_map_3d.html")
        except Exception as e:
            log.exception("joint tunnels: 3D map of condition %s failed: %s", lv, e)
        try:
            res["condition_reports"][lv] = condition_report(res, geo, specimens, counts, tab, lv, d)
        except Exception as e:
            log.exception("joint tunnels: report of condition %s failed: %s", lv, e)
    return res
