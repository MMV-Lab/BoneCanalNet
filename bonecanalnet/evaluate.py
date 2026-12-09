"""Evaluation against a reference pore segmentation.

Some data sets come with an independent segmentation of the pore system (for
example produced manually or with another tool).  It is *not* an input of the
pipeline; it is used here only to check the pipeline:

1. voxel agreement   - overlap (Dice, precision, recall) between the pore
                       space derived from the bone mask and the reference,
                       per bone, with a breakdown of where they differ
2. component agreement - number and size of connected pore components
3. descriptor agreement - the whole analysis is repeated with the reference
                       pores in place of the derived ones ("reference mode")
                       and the resulting descriptors are compared

    bonecanalnet evaluate results/Bone1 pores.tiff
"""
from __future__ import annotations

import html
import json
import logging
from pathlib import Path

import cc3d
import numpy as np
import pandas as pd
import tifffile

from .backend import Backend
from .config import Config
from .io import binarize, load_volume
from .segment import BONE, MACRO, CANAL, LACUNA, EXCLUDED, EXTERIOR, OTHER, upsample_labels

log = logging.getLogger("bonecanalnet")

DESCRIPTORS = [
    "TV", "BV/TV", "Po.V", "Po.V/Ti.V", "Po.tot", "Cl.V", "N.Cl", "Po.S", "Po.S/Po.V",
    "Po.Dm_mean", "Po.Dm_median", "Po.Dm_p95", "Po.Dm_skel_mean", "Po.Dm_skel_median", "B.Th_mean",
    "Po.b0", "Po.b1", "Conn.D", "Po.fractal_dim",
    "Po.Le_total", "Po.Le_density", "Po.Le_median", "N.branches", "N.junctions", "N.ends_blind",
    "N.network_components", "N.loops", "junction_degree_mean", "largest_component_length_fraction",
    "tortuosity_mean", "tortuosity_median", "orient_frac_longitudinal", "orient_frac_radial",
    "orient_frac_circumferential", "phi_mean", "orient_DA", "N.mouths_periosteal",
    "snow_N.pores", "snow_N.throats", "snow_coordination_mean",
]


def _overlap(a, b):
    tp = int(np.count_nonzero(a & b))
    na, nb = int(np.count_nonzero(a)), int(np.count_nonzero(b))
    return {"pipeline_voxels": na, "reference_voxels": nb, "TP": tp, "FP": na - tp, "FN": nb - tp,
            "dice": 2 * tp / max(na + nb, 1), "precision": tp / max(na, 1), "recall": tp / max(nb, 1),
            "iou": tp / max(na + nb - tp, 1)}


def voxel_agreement(out_dir, ref, cfg: Config, be: Backend, fig_dir=None):
    """Per-bone overlap between pipeline pore space and reference pores.
    Returns (overlap table, class breakdown table, component table)."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    c = int(meta["bones"]["coarse_factor"])
    nearest = tifffile.imread(out_dir / "labels" / "bone_index_coarse.tif")
    rows, brk, comps, shown = [], [], [], []
    tot = {}
    min_vox = max(int(cfg.vox3(cfg.min_pore_volume)), 1)
    for q in meta["qc"]:
        bone, idx = q["bone"], q["index"]
        bbox = tuple(slice(a, b) for a, b in q["bbox"])
        comp = tifffile.imread(out_dir / "labels" / f"{bone}_compartments.tif")
        gt = binarize(np.asarray(ref[bbox]), None)
        gt &= upsample_labels(nearest, c, bbox, comp.shape) == idx
        sets = {"all internal void": (comp == CANAL) | (comp == LACUNA) | (comp == MACRO) | (comp == EXCLUDED),
                "analysed pores (network + closed + macro)": (comp == CANAL) | (comp == LACUNA) | (comp == MACRO),
                "pore network": comp == CANAL}
        for name, m in sets.items():
            r = _overlap(m, gt)
            rows.append({"bone": bone, "pipeline_set": name, **r})
            t = tot.setdefault(name, {"pipeline_voxels": 0, "reference_voxels": 0, "TP": 0})
            for k in t:
                t[k] += r[k]
        ng = max(int(np.count_nonzero(gt)), 1)
        for code, name in ((CANAL, "pore network"), (LACUNA, "closed pores"), (MACRO, "macro void"),
                           (EXCLUDED, "excluded (film / roughness / noise)"), (EXTERIOR, "exterior (outside the envelope)"),
                           (BONE, "bone"), (OTHER, "other bone")):
            n = int(np.count_nonzero(gt & (comp == code)))
            brk.append({"bone": bone, "pipeline_class": name, "reference_voxels": n, "share_of_reference": n / ng})
        # connected components (26-connectivity), ignoring specks below min_pore_volume
        for who, m in (("reference", gt), ("pipeline", sets["analysed pores (network + closed + macro)"])):
            lab, n = be.label(m, 26)
            cnt = cc3d.statistics(lab)["voxel_counts"][1:] if n else np.zeros(0)
            be.release(lab)
            del lab
            big = np.sort(cnt[cnt >= min_vox])[::-1]
            comps.append({"bone": bone, "source": who, "components": int(len(big)),
                          "specks_below_min_pore_volume": int((cnt < min_vox).sum()),
                          "largest_component_voxels": int(big[0]) if len(big) else 0,
                          "largest_component_share": float(big[0] / max(cnt.sum(), 1)) if len(big) else np.nan,
                          "second_largest_voxels": int(big[1]) if len(big) > 1 else 0})
        if fig_dir is not None:
            shown.append(_error_figure(comp, gt, sets["all internal void"], bone, q["bbox"], Path(fig_dir)))
        del comp, gt, sets
    for name, t in tot.items():
        tp, na, nb = t["TP"], t["pipeline_voxels"], t["reference_voxels"]
        rows.append({"bone": "all", "pipeline_set": name, "pipeline_voxels": na, "reference_voxels": nb, "TP": tp,
                     "FP": na - tp, "FN": nb - tp, "dice": 2 * tp / max(na + nb, 1), "precision": tp / max(na, 1),
                     "recall": tp / max(nb, 1), "iou": tp / max(na + nb - tp, 1)})
    return pd.DataFrame(rows), pd.DataFrame(brk), pd.DataFrame(comps), [s for s in shown if s]


def _error_figure(comp, gt, void, bone, bbox, fig_dir):
    """Sections with agreement (blue), pipeline-only (red) and reference-only (green) voxels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    cm = ListedColormap(["#ffffff", "#c8c8c8", "#8f8f8f", "#bcd8f7", "#ec4647", "#00a878"])
    ax_long = int(np.argmax(comp.shape))
    other = tuple(a for a in range(3) if a != ax_long)
    fp = np.count_nonzero(void & ~gt, axis=other)
    fn = np.count_nonzero(gt & ~void, axis=other)
    occ = np.nonzero(np.count_nonzero(comp == BONE, axis=other))[0]
    if len(occ) == 0:
        return None
    zs, titles = [], []
    for cnt, t in ((fp, "most pipeline-only voxels"), (fn, "most reference-only voxels")):
        if cnt.max() > 0:                                   # no panel for a kind of error that does not occur
            zs.append(int(np.argmax(cnt))); titles.append(t)
    zs += np.percentile(occ, [20, 50, 80]).astype(int).tolist()
    titles += ["20 % of the length", "50 %", "80 %"]
    fig, axes = plt.subplots(1, len(zs), figsize=(5.2 * len(zs), 5.6), layout="constrained")
    for ax, z, t in zip(axes, zs, titles):
        c = np.take(comp, z, axis=ax_long); g = np.take(gt, z, axis=ax_long); v = np.take(void, z, axis=ax_long)
        img = np.zeros(c.shape, np.uint8)
        img[c == BONE] = 1; img[c == OTHER] = 2; img[v & g] = 3; img[v & ~g] = 4; img[g & ~v] = 5
        ys, xs = np.nonzero(img == 1)
        if len(ys):
            img = img[max(ys.min() - 6, 0):ys.max() + 7, max(xs.min() - 6, 0):xs.max() + 7]
        ax.imshow(img, cmap=cm, vmin=0, vmax=5, interpolation="nearest")
        ax.set_title(f"{t} (axis {ax_long} = {z + bbox[ax_long][0]})", fontsize=9, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.legend(handles=[Patch(facecolor=cm(1), label="bone"), Patch(facecolor=cm(2), label="other bone"),
                        Patch(facecolor=cm(3), label="pores: pipeline and reference agree"),
                        Patch(facecolor=cm(4), label="pipeline only"), Patch(facecolor=cm(5), label="reference only")],
               loc="outside lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle(f"{bone}: pipeline pore space vs. reference pores", x=0.01, ha="left", fontweight="bold")
    fig_dir.mkdir(parents=True, exist_ok=True)
    f = fig_dir / f"agreement_{bone}.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    return str(f)


def descriptor_agreement(pipeline_summary, reference_summary) -> pd.DataFrame:
    """Descriptors of the pipeline run next to those of the reference-mode run."""
    P = pd.read_csv(pipeline_summary).set_index("bone")
    R = pd.read_csv(reference_summary).set_index("bone")
    rows = []
    for b in P.index:
        if b not in R.index:
            continue
        for k in DESCRIPTORS:
            if k in P.columns and k in R.columns and pd.notna(P.loc[b, k]) and pd.notna(R.loc[b, k]):
                p, r = float(P.loc[b, k]), float(R.loc[b, k])
                rows.append({"bone": b, "descriptor": k, "pipeline": p, "reference": r, "difference": p - r,
                             "difference_pct": 100 * (p - r) / r if r else np.nan})
    return pd.DataFrame(rows)


def run(out_dir, reference_pores, bone_volume=None, reference_analysis=True):
    """Evaluate a finished pipeline run against a reference pore segmentation.
    Writes ``<out_dir>/evaluation/`` and returns the result tables."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    cfg = Config.from_dict(meta["config"])
    ev = out_dir / "evaluation"
    ev.mkdir(exist_ok=True)
    be = Backend.from_config(cfg)
    scratch = ev / "_scratch"
    scratch.mkdir(exist_ok=True)
    be.scratch = str(scratch)
    try:
        ref = load_volume(reference_pores, None)
        if list(ref.shape) != list(meta["shape"]) and int(cfg.downsample or 1) == 1:
            raise ValueError(f"reference pores {tuple(ref.shape)} and analysed volume {tuple(meta['shape'])} differ in shape")
        if int(cfg.downsample or 1) > 1:
            from .pipeline import _downsample
            ref = _downsample(ref, int(cfg.downsample), None)
        vox, brk, comps, figs = voxel_agreement(out_dir, ref, cfg, be, ev / "figures")
    finally:
        be.cleanup()
        try:
            scratch.rmdir()
        except OSError:
            pass
    vox.to_csv(ev / "voxel_agreement.csv", index=False)
    brk.to_csv(ev / "reference_voxels_by_pipeline_class.csv", index=False)
    comps.to_csv(ev / "component_agreement.csv", index=False)
    desc = pd.DataFrame()
    if reference_analysis:
        from .pipeline import run as run_pipeline
        bone_volume = bone_volume or meta["input"]
        rcfg = Config.from_dict({**meta["config"], "make_3d": False, "save_labels": False,
                                 "voxel_size": meta["config"]["voxel_size"] / int(cfg.downsample or 1)})
        log.info("reference-mode analysis: same pipeline with the reference pores as pore space")
        run_pipeline(bone_volume, ev / "reference_run", rcfg, specimen=meta["specimen"] + "_reference",
                     pore_reference=reference_pores)
    ref_summary = ev / "reference_run" / "summary.csv"
    if not reference_analysis and ref_summary.exists():
        # re-use an earlier reference-mode analysis if it was made with the same settings
        from .cohort import STUDY_SETTINGS
        rmeta = json.loads((ev / "reference_run" / "run.json").read_text(encoding="utf-8"))
        same = all(rmeta["config"].get(k) == meta["config"].get(k) for k in STUDY_SETTINGS)
        if same:
            log.info("re-using the existing reference-mode analysis in %s", ev / "reference_run")
        else:
            log.warning("the existing reference-mode analysis used other settings - descriptor agreement skipped")
            ref_summary = None
    if ref_summary is not None and ref_summary.exists():
        desc = descriptor_agreement(out_dir / "summary.csv", ref_summary)
        desc.to_csv(ev / "descriptor_agreement.csv", index=False)
    _report(ev, meta, vox, brk, comps, desc, figs, reference_pores)
    return {"voxel": vox, "breakdown": brk, "components": comps, "descriptors": desc}


def _report(ev, meta, vox, brk, comps, desc, figs, reference_pores):
    from .report import CSS, _img, _table
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Evaluation - {html.escape(meta['specimen'])}</title><style>{CSS}</style></head><body><main>",
         f"<h1>Evaluation against reference pores: {html.escape(meta['specimen'])}</h1>",
         f"<div class='sub'>reference: {html.escape(Path(str(reference_pores)).name)} · run: {html.escape(Path(str(meta.get('input', ''))).name)}</div>",
         "<div class='note'>The reference segmentation is used for validation only. The pipeline derives the pore space from the bone mask alone.</div>",
         "<h2>1 · Voxel agreement</h2>",
         "<p>Dice = 2·TP / (pipeline + reference). <i>All internal void</i> is the void enclosed by the bone envelope before any cleaning; "
         "<i>analysed pores</i> is what remains after surface films, shallow surface pits and specks below <code>min_pore_volume</code> are removed.</p>",
         _table(vox.drop(columns=["iou"]), floatfmt="{:.4f}", maxrows=200)]
    for f in figs:
        h.append(_img(f))
    h.append("<h2>2 · Where the reference pore voxels end up in the pipeline</h2>" + _table(brk, floatfmt="{:.5f}", maxrows=200))
    h.append("<h2>3 · Connected components</h2><p>Components with at least <code>min_pore_volume</code> voxels (26-connectivity).</p>" + _table(comps, maxrows=200))
    if len(desc):
        d = desc.copy()
        piv = d.pivot(index="descriptor", columns="bone", values="difference_pct").reindex(DESCRIPTORS).dropna(how="all")
        piv = piv[[b for b in pd.unique(d.bone) if b in piv.columns]].apply(lambda col: col.map(lambda v: "–" if pd.isna(v) else f"{v:+.2f}"))
        h.append("<h2>4 · Descriptor agreement</h2><p>The complete analysis was repeated with the reference pores as the pore space. "
                 "Difference = (pipeline − reference) / reference, in percent.</p>"
                 "<div class='note'>Counts of small components (<code>Po.b0</code>, <code>N.network_components</code>) and of openings "
                 "(<code>N.mouths_periosteal</code>) depend on exactly where the outer boundary of the pore system is drawn. They can differ "
                 "strongly between two outlines that agree in every other descriptor; a few components more or fewer are also a large percentage "
                 "of a small count.</div>" + _table(piv.reset_index(), maxrows=200))
        h.append("<details><summary>Values</summary>" + _table(d, maxrows=1000) + "</details>")
    h.append("</main></body></html>")
    (ev / "evaluation.html").write_text("".join(h), encoding="utf-8")
