"""Static figures (matplotlib).  One visual system for all plots:
categorical colour = identity (bone or orientation class, fixed order),
sequential blue = magnitude; thin marks, recessive axes, legends for >= 2 series."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, BoundaryNorm
from matplotlib.patches import Patch

from .segment import CLASS_NAMES

log = logging.getLogger("bonecanalnet")

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ORIENT = {"longitudinal": "#257de0", "radial": "#f47230", "circumferential": "#00b894", "oblique": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
# compartments: exterior, bone, macro void, pore network, closed pores, excluded, other bone
COMP = ListedColormap(["#ffffff", "#d9d9d9", "#fbe3b3", "#257de0", "#ec4647", "#9c9c9c", "#efefef"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "figure.dpi": 110, "figure.constrained_layout.use": True, "savefig.dpi": 160, "savefig.bbox": "tight", "lines.linewidth": 1.8,
})


def bone_colors(bones):
    return {b: SERIES[i % len(SERIES)] for i, b in enumerate(bones)}


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def _u(cfg, p=1):
    return cfg.unit if p == 1 else f"{cfg.unit}$^{p}$"


# ----------------------------------------------------------------------- QC slices
def bones_figure(pieces, names, analysed, info, cell, unit, path):
    """Which piece of the scan is which bone: three projections of the coarse
    piece map.  Analysed bones in strong colours, landmarks (fibula, patella)
    in their own colours, other small bones grey."""
    from matplotlib.patches import Patch
    colours = {"femur": "#1f77b4", "tibia": "#d95f02", "fibula": "#1b9e77", "patella": "#e7298a"}
    spare = ["#1f77b4", "#d95f02", "#7570b3", "#66a61e", "#e6ab02", "#a6761d"]
    n = int(pieces.max())
    lut = np.zeros((n + 1, 3), np.float32) + 1.0
    legend = []
    for i in range(1, n + 1):
        nm = names.get(i) or (analysed[i - 1] if i <= len(analysed) else None)
        col = colours.get(nm) or (spare[(i - 1) % len(spare)] if i <= len(analysed) else "#9a9a9a")
        lut[i] = matplotlib.colors.to_rgb(col)
        label = (nm or "other small bone") + ("" if i > len(analysed) else " (analysed)")
        if label not in [l for l, _ in legend]:
            legend.append((label, col))
    views = [(1, "seen along the rows (y)"), (2, "seen along the columns (x)"), (0, "seen along the slices (z)")]
    shp = pieces.shape
    widths = [shp[2], shp[1], shp[2]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 7.5), gridspec_kw={"width_ratios": widths})
    for a, (ax, title) in zip(axes, views):
        occ = pieces > 0
        first = occ.argmax(axis=ax)                                   # the piece nearest to the viewer
        lab = np.take_along_axis(pieces, np.expand_dims(first, ax), ax).squeeze(ax)
        lab[~occ.any(axis=ax)] = 0
        depth = occ.sum(axis=ax).astype(np.float32)
        shade = 0.55 + 0.45 * (depth / max(float(depth.max()), 1.0)) ** 0.5
        img = 1.0 - (1.0 - lut[lab]) * shade[..., None]
        img[lab == 0] = 1.0
        a.imshow(img, interpolation="nearest", aspect="equal")
        a.set_title(title, fontsize=9)
        a.set_xticks([]); a.set_yticks([])
        a.set_ylabel("slices (z) \u2192" if ax != 0 else "rows (y) \u2192", fontsize=8)
        a.invert_yaxis() if False else None
    k = info.get("knee") or {}
    txt = f"names: {info.get('naming', '')}"
    if k:
        txt += f"  |  bend of the knee {k.get('flexion_deg', float('nan')):.0f}\u00b0  |  fibula: {k.get('fibula') or 'not found'}  |  patella: {k.get('patella') or 'not found'}"
    fig.suptitle("Bones found in the scan\n" + txt, fontsize=10, x=0.01, ha="left")
    fig.legend(handles=[Patch(color=c_, label=l) for l, c_ in legend], loc="lower center", ncol=min(len(legend), 6), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def qc_figure(res, cfg, path):
    """Sections of the label volume: is the pore space what it should be?"""
    roi, slices = res["roi"], res["qc_slices"]
    if not slices:
        return None
    wr = [2.2 if s_["kind"] == "longitudinal" else 1 for s_ in slices]
    fig, axes = plt.subplots(1, len(slices), figsize=(4.2 * sum(wr), 4.4), gridspec_kw={"width_ratios": wr},
                             squeeze=False)
    norm = BoundaryNorm(np.arange(-0.5, 7.5), COMP.N)
    for ax, s_ in zip(axes[0], slices):
        ax.imshow(s_["image"], cmap=COMP, norm=norm, interpolation="nearest")
        ax.set_title(s_["title"], fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    handles = [Patch(facecolor=COMP(k), edgecolor="#bdbdbd", label=CLASS_NAMES[k]) for k in (1, 3, 2, 4, 5, 6)]
    fig.legend(handles=handles, loc="outside lower center", ncol=6, fontsize=8)
    fig.suptitle(f"{roi.name}: pore-space compartments (quality control)", x=0.01, ha="left", fontweight="bold")
    return _save(fig, path)


def threshold_figure(results, cfg, path):
    """Pore-size spectrum of the whole internal void (and the macro-void threshold, if used)."""
    fig, axes = plt.subplots(1, len(results), figsize=(4.4 * len(results), 3.2), squeeze=False)
    for ax, r in zip(axes[0], results):
        sp = r["qc"].get("spectrum") or {}
        ax.set_title(r["roi"].name)
        if "log2_edges" not in sp:
            ax.text(0.5, 0.5, "no internal void", ha="center", transform=ax.transAxes, color=INK2)
            continue
        e = 2 ** np.array(sp["log2_edges"]) * cfg.voxel_size
        h = np.array(sp["hist_vol_weighted"], float)
        ax.stairs(h / h.sum(), e, color=SERIES[0], fill=True, alpha=0.9)
        T = r["qc"]["macro_threshold_vox"] * cfg.voxel_size
        if np.isfinite(T):
            ax.axvline(T, color=INK, lw=1)
            ax.annotate(f"macro-void threshold\n{T:.3g} {cfg.unit} ({r['qc']['macro_threshold_info'].get('method')})",
                        (T, ax.get_ylim()[1] * 0.9), xytext=(4, 0), textcoords="offset points", fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set_xlabel(f"local pore diameter ({_u(cfg)})"); ax.set_ylabel("fraction of void volume")
    fig.suptitle("Pore-size spectrum of the internal void (local thickness, volume-weighted)",
                 x=0.01, ha="left", fontsize=10)
    return _save(fig, path)


# ------------------------------------------------------------------- distributions
def _log_axis(ax):
    from matplotlib.ticker import ScalarFormatter, NullFormatter, LogLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=12))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.ticklabel_format(axis="x", style="plain")


def distribution_figure(br, dist_tab, cfg, path):
    bones = list(br.bone.unique())
    col = bone_colors(bones)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    for ax, q, xl, title in ((axes[0, 0], "pore_diameter_volume_weighted", f"pore diameter ({_u(cfg)})",
                              "Pore diameter, volume-weighted (local thickness)"),
                             (axes[1, 1], "bone_thickness_volume_weighted", f"bone thickness ({_u(cfg)})",
                              "Bone thickness, volume-weighted (local thickness)")):
        d = dist_tab[dist_tab.quantity == q] if len(dist_tab) else dist_tab
        for b in bones:
            dd = d[d.bone == b] if len(d) else d
            if len(dd):      # density per log-diameter: equal areas = equal volume fractions
                e = np.r_[dd.bin_lo.values, dd.bin_hi.values[-1]]
                ax.stairs(dd.density.values * 0.5 * (e[:-1] + e[1:]), e, color=col[b], label=b, lw=1.8)
        _log_axis(ax)
        ax.set_xlabel(xl); ax.set_ylabel("volume fraction per ln(size)"); ax.set_title(title)
    specs = [(axes[0, 1], "diameter", f"branch diameter ({_u(cfg)})", "Branch diameter, length-weighted", True, True),
             (axes[0, 2], "length", f"branch length ({_u(cfg)})", "Branch length", True, False),
             (axes[1, 0], "tortuosity", "tortuosity (path / chord)", "Branch tortuosity", False, False),
             (axes[1, 2], "radial_pos", "radial position (0 bone axis – 1 outer surface)", "Radial position, length-weighted", False, True)]
    for ax, v, xl, title, logx, lw in specs:
        x_all = br[v].replace([np.inf, -np.inf], np.nan).dropna()
        if len(x_all) == 0:
            ax.set_visible(False); continue
        lo, hi = np.percentile(x_all, [0.5, 99.5])
        if v == "tortuosity":
            lo, hi = 1.0, max(np.percentile(x_all, 97), 1.05)
        bins = np.geomspace(max(lo, 1e-9), max(hi, lo * 1.01), 25) if logx else np.linspace(lo, hi, 31)
        for b in bones:
            d_ = br[br.bone == b]
            x = d_[v].replace([np.inf, -np.inf], np.nan).dropna()
            if len(x) < 2:
                continue
            w = d_.loc[x.index, "length"] if lw else None
            h, e = np.histogram(x, bins=bins, weights=w, density=True)
            ax.stairs(h, e, color=col[b], label=b, lw=1.8)
        if logx:
            _log_axis(ax)
        ax.set_xlabel(xl); ax.set_ylabel("probability density"); ax.set_title(title)
    axes[0, 0].legend(title="bone")
    return _save(fig, path)


# --------------------------------------------------------------------- orientation
def orientation_figure(results, cfg, path):
    n = len(results)
    fig, axes = plt.subplots(3, n, figsize=(4.3 * n, 10), squeeze=False)
    for j, r in enumerate(results):
        p, name = r["points"], r["roi"].name
        if not p:
            for i in range(3):
                axes[i, j].set_visible(False)
            continue
        phi, theta, dl, cls = p["phi"], p["theta"], p["dl"], p["cls"]
        ax = axes[0, j]
        h, e = np.histogram(phi, bins=np.linspace(0, 90, 19), weights=dl)
        ax.bar(0.5 * (e[:-1] + e[1:]), h / h.sum(), width=4.2, color=SERIES[0])
        # expectation for isotropic directions: p(phi) ~ sin(phi)
        iso = np.diff(-np.cos(np.radians(e)))
        ax.plot(0.5 * (e[:-1] + e[1:]), iso, color=INK, lw=1, label="isotropic expectation")
        ax.set_xlabel("φ: angle to bone long axis (°)"); ax.set_ylabel("fraction of network length")
        ax.set_title(f"{name}: longitudinal ← φ → transverse"); ax.legend(fontsize=7)
        ax = axes[1, j]
        H, xe, ye = np.histogram2d(phi, theta, bins=[18, 18], range=[[0, 90], [0, 90]], weights=dl)
        im = ax.pcolormesh(xe, ye, (H / H.sum()).T, cmap=SEQ)
        ax.set_xlabel("φ (°)"); ax.set_ylabel("θ (°): radial 0 – 90 circumferential")
        ax.set_title("Orientation map (length fraction)"); ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax = axes[2, j]
        tot = dl.sum()
        vals = [dl[cls == c].sum() / tot for c in ORIENT]
        bars = ax.barh(list(ORIENT), vals, color=list(ORIENT.values()), height=0.5)
        for b_, v in zip(bars, vals):
            ax.text(v + 0.01, b_.get_y() + b_.get_height() / 2, f"{100 * v:.1f} %", va="center", fontsize=8)
        ax.set_xlim(0, max(vals) * 1.25 + 0.02); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlabel("fraction of network length"); ax.set_title("Orientation classes")
    return _save(fig, path)


# ------------------------------------------------------------------------ profiles
def profile_figure(prof, results, cfg, path):
    bones = [r["roi"].name for r in results]
    col = bone_colors(bones)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4))
    lab = {"axial": "normalised axial position along the bone", "radial": "radial position (0 bone axis – 1 outer surface)",
           "sector": "angular sector around the bone axis (°)"}
    for i, name in enumerate(("axial", "radial", "sector")):
        ax = axes[0, i]
        for b in bones:
            d = prof[(prof.bone == b) & (prof.profile == name)] if len(prof) else prof
            if len(d):
                ax.plot(0.5 * (d.bin_lo + d.bin_hi), 100 * d.pore_fraction, marker="o", ms=3.5, color=col[b], label=b)
        ax.set_xlabel(lab[name]); ax.set_ylabel("porosity Po.V/Ti.V (%)")
        ax.set_title(f"Porosity profile: {name}")
        ax.set_ylim(bottom=0)
        # skeleton based: length density per bin
        ax = axes[1, i]
        for r in results:
            p, b = r["points"], r["roi"].name
            if not p:
                continue
            val = {"axial": p["axial_pos"], "radial": p["radial_pos"], "sector": p["sector_angle"]}[name]
            ok = np.isfinite(val)
            rng = (0, 360) if name == "sector" else (0, 1)
            nb = {"axial": cfg.n_axial_bins, "radial": cfg.n_depth_bins, "sector": cfg.n_sectors}[name]
            e = np.linspace(*rng, nb + 1)
            num, _ = np.histogram(val[ok], bins=e, weights=(p["radius"] * 2 * p["dl"])[ok])
            den, _ = np.histogram(val[ok], bins=e, weights=p["dl"][ok])
            with np.errstate(invalid="ignore", divide="ignore"):
                ax.plot(0.5 * (e[:-1] + e[1:]), num / den, marker="o", ms=3.5, color=col[b], label=b)
        ax.set_xlabel(lab[name]); ax.set_ylabel(f"mean pore diameter ({_u(cfg)})")
        ax.set_title(f"Pore calibre profile: {name}")
    axes[0, 0].legend(title="bone")
    return _save(fig, path)


# ------------------------------------------------------------------------- network
def network_figure(br, nd, ncomp, paths, cfg, path, mouths=None):
    bones = list(br.bone.unique())
    col = bone_colors(bones)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8))
    ax = axes[0, 0]
    kmax = int(min(nd.degree.max(), 8))
    wd = 0.8 / len(bones)
    for i, b in enumerate(bones):
        d = nd[nd.bone == b]
        c = np.bincount(d.degree.clip(upper=kmax), minlength=kmax + 1)[1:]
        ax.bar(np.arange(1, kmax + 1) + (i - (len(bones) - 1) / 2) * wd, c / max(c.sum(), 1), width=wd * 0.9, color=col[b], label=b)
    ax.set_xlabel("node degree (1 = end, ≥3 = junction)"); ax.set_ylabel("fraction of nodes")
    ax.set_xticks(range(1, kmax + 1))
    ax.set_xticklabels([str(k) for k in range(1, kmax)] + [f"≥{kmax}"])
    ax.set_title("Node degree distribution"); ax.legend(title="bone"); ax.grid(axis="x", visible=False)
    ax = axes[0, 1]
    kinds = ["junction", "end_blind", "end_periosteal", "end_endosteal"]
    for i, b in enumerate(bones):
        d = nd[nd.bone == b]
        c = [(d.kind == k).sum() for k in kinds]
        ax.bar(np.arange(4) + (i - (len(bones) - 1) / 2) * wd, c, width=wd * 0.9, color=col[b])
    ax.set_xticks(range(4)); ax.set_xticklabels(["junctions", "blind ends", "periosteal\nopenings", "endosteal\nopenings"])
    ax.set_ylabel("count"); ax.set_title("Node types"); ax.grid(axis="x", visible=False)
    ax = axes[0, 2]
    types = ["link", "terminal", "isolated", "cycle"]
    for i, b in enumerate(bones):
        d = br[br.bone == b]
        c = [d.length[d.type == t].sum() for t in types]
        ax.bar(np.arange(4) + (i - (len(bones) - 1) / 2) * wd, np.array(c) / max(sum(c), 1e-9), width=wd * 0.9, color=col[b])
    ax.set_xticks(range(4)); ax.set_xticklabels(["junction–\njunction", "junction–\nend", "isolated\nsegment", "closed\nloop"])
    ax.set_ylabel("fraction of network length"); ax.set_title("Branch topology"); ax.grid(axis="x", visible=False)
    ax = axes[1, 0]
    for b in bones:
        d = ncomp[ncomp.bone == b] if len(ncomp) else ncomp
        if len(d):
            s = np.sort(d.length.values)[::-1]
            ax.plot(np.arange(1, len(s) + 1), s, marker="o", ms=3.5, color=col[b], label=b)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("network component rank"); ax.set_ylabel(f"component length ({_u(cfg)})")
    ax.set_title("Connected components (rank–size)")
    ax = axes[1, 1]
    if len(paths):
        for b in bones:
            d = paths[paths.bone == b]
            if len(d):
                ax.scatter(d.path_length, d.bottleneck_radius * 2, s=22, color=col[b], edgecolor="white", linewidth=0.8, label=b)
        ax.set_xlabel(f"shortest periosteal→endosteal path ({_u(cfg)})"); ax.set_ylabel(f"bottleneck diameter ({_u(cfg)})")
        ax.set_title("Transcortical paths")
    elif mouths is not None and len(mouths):
        m = mouths[mouths.side == "periosteal"]
        bins = np.geomspace(max(m.equiv_diameter.min(), 1e-9), m.equiv_diameter.max() * 1.01, 22)
        for b in bones:
            d = m[m.bone == b]
            if len(d):
                h, e = np.histogram(d.equiv_diameter, bins=bins)
                ax.stairs(h, e, color=col[b], label=b, lw=1.8)
        _log_axis(ax)
        ax.set_xlabel(f"equivalent diameter of the opening ({_u(cfg)})"); ax.set_ylabel("number of openings")
        ax.set_title("Openings of the pore system to the outer surface")
    else:
        ax.text(0.5, 0.5, "no openings found", ha="center", transform=ax.transAxes, color=INK2)
        ax.set_title("Openings")
    ax = axes[1, 2]
    sel = br[(br.length >= br.length.quantile(0.005)) & (br.diameter <= br.diameter.quantile(0.999))]
    hb = ax.hexbin(sel.length, sel.diameter, gridsize=28, xscale="log", yscale="log", cmap=SEQ, mincnt=1,
                   linewidths=0, bins="log")
    ax.set_xlabel(f"branch length ({_u(cfg)})"); ax.set_ylabel(f"branch diameter ({_u(cfg)})")
    ax.set_title("Length vs. diameter (all bones)"); ax.grid(False)
    fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03, label="branches (log scale)")
    return _save(fig, path)


def ci_figure(boot, cfg, path):
    """Forest plot of block-bootstrap confidence intervals."""
    if boot is None or len(boot) == 0:
        return None
    stats_ = list(boot.statistic.unique())
    bones = list(boot.bone.unique())
    col = bone_colors(bones)
    ncol = 5
    nrow = int(np.ceil(len(stats_) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol, 2.3 * nrow), squeeze=False)
    for ax, s in zip(axes.ravel(), stats_):
        d = boot[boot.statistic == s]
        for i, b in enumerate(bones):
            r = d[d.bone == b]
            if len(r):
                r = r.iloc[0]
                ax.plot([r.ci_lo, r.ci_hi], [i, i], color=col[b], lw=2, solid_capstyle="round")
                ax.plot(r.estimate, i, "o", color=col[b], ms=6, mec="white", mew=1.2)
        ax.set_yticks(range(len(bones))); ax.set_yticklabels(bones); ax.invert_yaxis()
        ax.set_ylim(len(bones) - 0.5, -0.5)
        ax.set_title(s.replace("_", " "), fontsize=8.5); ax.grid(axis="y", visible=False)
        ax.tick_params(labelsize=7.5)
    for ax in axes.ravel()[len(stats_):]:
        ax.set_visible(False)
    fig.suptitle("Estimates with 95 % spatial block-bootstrap confidence intervals", x=0.01, ha="left", fontsize=10, fontweight="bold")
    return _save(fig, path)


def projection_figure(results, cfg, path):
    """Skeleton projections coloured by canal diameter (static 3D substitute)."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 5.2), squeeze=False)
    vmax = max((np.percentile(2 * r["points"]["radius"], 97) for r in results if r["points"]), default=1)
    sc = None
    for ax, r in zip(axes[0], results):
        p = r["points"]
        ax.set_title(r["roi"].name); ax.set_aspect("equal"); ax.grid(False)
        if not p:
            continue
        c = p["coords"]
        k = max(1, len(c) // 60000)
        sc = ax.scatter(c[::k, 2], c[::k, 0], c=2 * p["radius"][::k], s=1.2, cmap=SEQ, vmin=0, vmax=vmax, linewidths=0)
        ax.invert_yaxis(); ax.set_xlabel(f"x ({_u(cfg)})"); ax.set_ylabel(f"z ({_u(cfg)})")
    if sc is not None:
        fig.colorbar(sc, ax=axes[0].tolist(), fraction=0.025, pad=0.02, label=f"pore diameter ({_u(cfg)})")
    fig.suptitle("Pore-network centre-lines (projection along y)", x=0.01, ha="left", fontweight="bold")
    return _save(fig, path)


def all_figures(results, summary, tables, st, cfg, outdir: Path):
    outdir = Path(outdir)
    figs = {}
    br, nd = tables["branches"], tables["nodes"]
    for r in results:
        f = qc_figure(r, cfg, outdir / f"qc_{r['roi'].name}.png")
        if f:
            figs[f"qc_{r['roi'].name}"] = f
    figs["pore_size_spectrum"] = threshold_figure(results, cfg, outdir / "pore_size_spectrum.png")
    if len(br):
        figs["distributions"] = distribution_figure(br, tables["distributions"], cfg, outdir / "distributions.png")
        figs["orientation"] = orientation_figure(results, cfg, outdir / "orientation.png")
        figs["profiles"] = profile_figure(tables["profiles"], results, cfg, outdir / "profiles.png")
        figs["network"] = network_figure(br, nd, tables["network_components"], tables["transcortical_paths"], cfg,
                                         outdir / "network.png", tables.get("mouths"))
        figs["projection"] = projection_figure(results, cfg, outdir / "skeleton_projection.png")
        f = ci_figure(st.get("bootstrap_ci"), cfg, outdir / "bootstrap_ci.png")
        if f:
            figs["bootstrap_ci"] = f
    return figs
