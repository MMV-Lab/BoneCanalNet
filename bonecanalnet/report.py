"""Self-contained HTML report for one specimen."""
from __future__ import annotations

import base64
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = [
    ("Volumes", [("TV", "Total (envelope) volume", 3), ("BV", "Bone volume", 3), ("Po.V", "Pore-network volume", 3),
                 ("Cl.V", "Closed-pore volume", 3), ("Ma.V", "Macro-void volume (if separated)", 3),
                 ("excluded_void_V", "Excluded void (surface films, roughness, noise)", 3)]),
    ("Fractions", [("BV/TV", "Bone volume fraction", "%"), ("Po.V/Ti.V", "Porosity of the pore network", "%"),
                   ("Cl.V/Ti.V", "Closed porosity", "%"), ("Po.tot", "Total porosity (all internal void)", "%")]),
    ("Pore and bone size", [("Po.Dm_mean", "Pore diameter, volume-weighted mean (local thickness; Tb.Sp)", 1),
                            ("Po.Dm_median", "… median", 1), ("Po.Dm_p95", "… 95th percentile", 1), ("Po.Dm_max", "… largest inscribed sphere", 1),
                            ("Po.Dm_skel_mean", "Pore diameter along the skeleton, length-weighted", 1),
                            ("Po.Dm_skel_median", "… median over branches", 1),
                            ("B.Th_mean", "Bone thickness, volume-weighted mean (Tb.Th / cortex)", 1), ("B.Th_median", "… median", 1),
                            ("Po.S/Po.V", "Specific pore surface", -1), ("BS/BV", "Specific bone surface", -1),
                            ("dist_to_pore_median", "Bone-to-pore distance, median", 1), ("dist_to_pore_p95", "… 95th percentile", 1),
                            ("Po.fractal_dim", "Box-counting dimension of the pore space", 0)]),
    ("Network", [("Po.Le_total", "Total network length", 1), ("Po.Le_density", "Length density", -2), ("N.branches", "Branches", 0),
                 ("N.junctions", "Junctions", 0), ("N.ends_blind", "Blind ends", 0), ("N.network_components", "Connected components", 0),
                 ("largest_component_length_fraction", "Largest component (share of length)", "%"),
                 ("N.loops", "Independent loops (graph)", 0), ("Po.b1", "Independent loops (voxel topology, β₁)", 0),
                 ("Conn.D", "Connectivity density of the pore space β₁/Ti.V", -3), ("B.Conn.D", "Connectivity density of the bone phase", -3),
                 ("junction_degree_mean", "Mean junction degree", 0), ("Po.Le_median", "Branch length, median", 1),
                 ("tortuosity_mean", "Tortuosity, length-weighted mean", 0)]),
    ("Orientation", [("orient_frac_longitudinal", "Longitudinal (length fraction)", "%"), ("orient_frac_radial", "Radial", "%"),
                     ("orient_frac_circumferential", "Circumferential", "%"), ("orient_frac_oblique", "Oblique", "%"),
                     ("phi_mean", "Mean angle to long axis φ (°)", 0), ("orient_DA", "Degree of anisotropy (1 − λ₃/λ₁)", 0)]),
    ("Openings", [("N.mouths_periosteal", "Openings to the outer surface (voxel-based)", 0),
                  ("mouth_area_periosteal", "… total area", 2), ("surface_porosity_periosteal", "… share of the outer surface", "%"),
                  ("N.openings_periosteal", "Openings reached by the skeleton", 0),
                  ("N.openings_endosteal", "Openings to the macro void", 0),
                  ("N.transcortical_paths", "Outer-surface → macro-void paths", 0),
                  ("hydraulic_conductance", "Hydraulic conductance (Poiseuille model)", "cond")]),
    ("Closed pores", [("N.Cl", "Number", 0), ("N.Cl/BV", "Number density", -3), ("Cl.V_mean", "Mean volume", 3)]),
    ("SNOW2 pore network (PoreSpy)", [("snow_N.pores", "Pore bodies", 0), ("snow_N.throats", "Throats", 0),
                                      ("snow_coordination_mean", "Mean coordination number", 0),
                                      ("snow_pore_diameter_mean", "Pore inscribed diameter", 1), ("snow_throat_diameter_mean", "Throat inscribed diameter", 1),
                                      ("snow_constriction_ratio_mean", "Throat / pore diameter ratio", 0),
                                      ("snow_downsample", "Down-sampling used for SNOW2", 0)]),
]


def _fmt(v, kind, unit):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if kind == "%":
        return f"{100 * v:.2f} %"
    if kind == "cond":
        return f"{v:.3g} {unit}³/(Pa·s)"
    if kind == 0:
        return f"{v:.0f}" if abs(v - round(v)) < 1e-9 and abs(v) < 1e9 else f"{v:.3g}"
    u = {1: unit, 2: f"{unit}²", 3: f"{unit}³", -1: f"1/{unit}", -2: f"1/{unit}²", -3: f"1/{unit}³"}[kind]
    return f"{v:.4g} {u}"


def _img(path):
    b = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b}" loading="lazy">'


CSS = """
body{font:14px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#191919;margin:0;background:#fafafa}
main{max-width:1180px;margin:0 auto;padding:28px 24px 60px}
h1{font-size:24px;margin:0 0 4px} h2{font-size:18px;margin:36px 0 10px;border-bottom:1px solid #e3e3e3;padding-bottom:6px}
h3{font-size:14px;margin:18px 0 6px} .sub{color:#666}
table{border-collapse:collapse;width:100%;background:#fff;font-size:13px}
th,td{padding:5px 10px;border-bottom:1px solid #eee;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal} thead th{border-bottom:2px solid #ccc;background:#f4f4f4}
tr.grp td{background:#f4f4f4;font-weight:600;text-align:left}
img{max-width:100%;border:1px solid #e3e3e3;background:#fff;margin:6px 0}
.note{background:#fff7e0;border-left:3px solid #f2a600;padding:8px 12px;margin:10px 0;font-size:13px}
.scroll{overflow-x:auto} code{background:#f0f0f0;padding:1px 4px;border-radius:3px} a{color:#1b64be}
details{margin:8px 0} summary{cursor:pointer;font-weight:600}
.na{color:#999} th[title]{cursor:help} .cols{color:#555;font-size:12.5px;margin:4px 0 14px} .cols b{color:#333}
a.corr{border-bottom:1px dotted #1b64be;text-decoration:none}
"""


MACRO_ONLY = ("N.openings_endosteal", "N.transcortical_paths", "hydraulic_conductance")   # only defined with a macro void


class Html(str):
    """A table cell that is already HTML (a link); it is not escaped."""


def _cell(v, floatfmt):
    if isinstance(v, Html):
        return str(v)
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)) or v is pd.NA or (isinstance(v, str) and not v.strip()):
        return "<span class='na' title='not applicable or not available'>–</span>"
    if isinstance(v, (float, np.floating)):
        return floatfmt.format(v)
    return html.escape(str(v))


def _table(df: pd.DataFrame, floatfmt="{:.4g}", maxrows=60, labels=None, source=None):
    """HTML table.  Missing values are shown as a dash.  ``labels``: column ->
    header text (the column name of the CSV file stays as tooltip).
    ``source``: name of the file that holds all rows, mentioned if the table
    is cut at ``maxrows``."""
    if df is None or len(df) == 0:
        return "<p class='sub'>not available</p>"
    n_all = len(df)
    df = df.head(maxrows)
    labels = labels or {}
    h = "<div class='scroll'><table><thead><tr>" + "".join(
        f"<th title='{html.escape(str(c))}'>{html.escape(str(labels.get(c, c)))}</th>" for c in df.columns) + "</tr></thead><tbody>"
    for _, r in df.iterrows():
        h += "<tr>" + "".join(f"<td>{_cell(v, floatfmt)}</td>" for v in r) + "</tr>"
    h += "</tbody></table></div>"
    if n_all > len(df):
        h += f"<p class='sub'>The first {len(df)} of {n_all} rows are shown" + (f"; all rows are in <code>{html.escape(source)}</code>" if source else "") + ".</p>"
    return h


def _inline_md(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r"<a href='\2'>\1</a>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", t)
    return t


def markdown_to_html(text, title="Methods"):
    """A small Markdown renderer for the documents of this package (headings,
    paragraphs, lists, tables, code blocks, bold, italics, code, links) - so
    that METHODS.md and README.md can be read in a browser (docs/ of the repository)."""
    out, para, lst, tbl, code = [], [], [], [], None

    def flush():
        nonlocal para, lst, tbl
        if para:
            out.append("<p>" + _inline_md(" ".join(para)) + "</p>"); para = []
        if lst:
            tag = lst[0][0]
            out.append(f"<{tag}>" + "".join(f"<li>{_inline_md(x)}</li>" for _, x in lst) + f"</{tag}>"); lst = []
        if tbl:
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in tbl if not re.match(r"^\s*\|?[\s:|-]+\|?\s*$", r)]
            if rows:
                out.append("<div class='scroll'><table class='md'><thead><tr>" + "".join(f"<th>{_inline_md(c)}</th>" for c in rows[0]) + "</tr></thead><tbody>"
                           + "".join("<tr>" + "".join(f"<td>{_inline_md(c)}</td>" for c in r) + "</tr>" for r in rows[1:]) + "</tbody></table></div>")
            tbl = []

    for line in text.splitlines():
        if code is not None:
            if line.strip().startswith("```"):
                out.append("<pre>" + html.escape("\n".join(code)) + "</pre>"); code = None
            else:
                code.append(line)
            continue
        if line.strip().startswith("```"):
            flush(); code = []; continue
        m = re.match(r"^(#{1,5})\s+(.*)$", line)
        if m:
            flush()
            n = len(m.group(1))
            num = re.match(r"^(\d+(?:\.\d+)*[a-z]?)\.?\s", m.group(2))    # "9.10 The tunnels ..." -> id sec-9-10, the target of the links from the reports
            anchor = "sec-" + num.group(1).replace(".", "-") if num else re.sub(r"[^a-z0-9]+", "-", m.group(2).lower()).strip("-")
            out.append(f"<h{n} id='{anchor}'>{_inline_md(m.group(2))}</h{n}>"); continue
        if line.strip().startswith("|"):
            if para or lst:
                flush()
            tbl.append(line); continue
        m = re.match(r"^\s*([-*]|\d+\.)\s+(.*)$", line)
        if m:
            if para or tbl:
                flush()
            lst.append(("ol" if m.group(1)[0].isdigit() else "ul", m.group(2))); continue
        if not line.strip():
            flush(); continue
        if lst and line.startswith(" "):                     # continuation of a list item
            lst[-1] = (lst[-1][0], lst[-1][1] + " " + line.strip()); continue
        if tbl or lst:
            flush()
        para.append(line.strip())
    flush()
    css = CSS + " main{max-width:960px} table.md td,table.md th{text-align:left;white-space:normal;vertical-align:top} p{margin:10px 0} li{margin:5px 0}"
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{css}</style></head><body><main>"
            + "\n".join(out) + "</main></body></html>")


DOCUMENTS = {"METHODS.md": ("METHODS.html", "BoneCanalNet - methods"), "README.md": ("README.html", "BoneCanalNet")}


def docs_folder():
    """The folder ``docs`` of the repository, which holds the browser versions of METHODS.md and README.md.

    The reports link to these files; nothing is copied next to a report.  The folder is looked for beside the package
    (a clone of the repository installed with ``pip install -e .``), or where the environment variable
    ``BONECANALNET_DOCS`` points.  Returns None if it is not found."""
    import os
    cands = [Path(os.environ["BONECANALNET_DOCS"])] if os.environ.get("BONECANALNET_DOCS") else []
    cands.append(Path(__file__).resolve().parent.parent / "docs")
    for p in cands:
        if (p / "METHODS.html").exists():
            return p
    return None


def methods_link(section=None):
    """Link from a report to ``docs/METHODS.html`` of the repository (to one of its sections, e.g. "9" or "9.10").
    Plain text naming the file if the folder is not found."""
    d = docs_folder()
    if d is None:
        return "<code>docs/METHODS.html</code> of the BoneCanalNet repository"
    anchor = "#sec-" + str(section).replace(".", "-") if section else ""
    return f"<a href='{(d / 'METHODS.html').as_uri()}{anchor}'><code>docs/METHODS.html</code></a> of the BoneCanalNet repository"


def build_docs(repo=None):
    """Write the browser versions of the documents of the repository: ``docs/METHODS.html`` and ``docs/README.html``.
    Run it again (``bonecanalnet docs``) after METHODS.md or README.md was edited.  Returns the files written."""
    repo = Path(repo) if repo else Path(__file__).resolve().parent.parent
    out = repo / "docs"
    out.mkdir(exist_ok=True)
    done = []
    for name, (target, title) in DOCUMENTS.items():
        src = repo / name
        if not src.exists():
            continue
        text = src.read_text(encoding="utf-8")
        for other, (t2, _) in DOCUMENTS.items():           # links between the two documents stay inside docs/
            text = text.replace(f"](./{other}", f"]({t2}").replace(f"]({other}", f"]({t2}")
        (out / target).write_text(markdown_to_html(text, title), encoding="utf-8")
        done.append(out / target)
    return done


def _backend_text(b):
    """'gpu cuda:0, 97 % of the distance computations' / 'cpu'."""
    if b.get("gpu_share") is not None and (b.get("gpu") or b.get("gpu_disabled")):
        t = f"GPU {b.get('gpu') or ''} · {100 * b['gpu_share']:.0f} % of the distance computations on the GPU"
        return t + (" · GPU session lost during the run" if b.get("gpu_disabled") else "")
    return b.get("backend", "cpu")


def write(out: Path, specimen, summary, tables, st, figs, meta, cfg):
    u = cfg.unit
    bones = summary.bone.tolist()
    S = summary.set_index("bone")
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>BoneCanalNet – {html.escape(specimen)}</title><style>{CSS}</style></head><body><main>"]
    h.append(f"<h1>Pore-network analysis: {html.escape(specimen)}</h1>")
    h.append(f"<div class='sub'>volume {meta['shape']} voxels · voxel size {cfg.voxel_size:g} {u} · backend {_backend_text(meta['backend'])} "
             f"({meta['backend']['threads']} threads) · run time {meta['total_seconds']} s · BoneCanalNet {meta['versions']['bonecanalnet']}</div>")
    if cfg.unit == "vox":
        h.append("<div class='note'>No physical voxel size was given: all lengths are in voxels. Set <code>voxel_size</code> and <code>unit</code> to obtain physical units.</div>")
    if str(getattr(cfg, "anatomy", "generic")).lower() == "knee":
        h.append("<div class='note'>Femur and tibia are told apart by the fibula and the patella (or by <code>femur_towards</code>). Check the "
                 "figure \"Bones found in the scan\" to confirm the names, and the QC figures to confirm that the pore space (blue) is what you "
                 "expect, before using the numbers.</div>")
    else:
        h.append("<div class='note'>Bone names are assigned by decreasing volume (<code>bone_names</code>, <code>bone_order</code>). Check the QC figures "
                 "below to confirm the identity of each bone and that the pore space (blue) is what you expect before using the numbers.</div>")
    if meta.get("pore_reference"):
        h.append(f"<div class='note'><b>Reference mode:</b> the pore space was taken from <code>{html.escape(Path(str(meta['pore_reference'])).name)}</code>, "
                 "not derived from the bone mask.</div>")
    if str((meta.get("config") or {}).get("analysis", "full")).lower() == "joint_tunnels":
        from .pipeline import SCOPE_NOTE
        h.append(f"<div class='note'><b>Joint tunnels only.</b> {SCOPE_NOTE} The tunnels themselves are listed in <a href='joint_tunnels/tunnel_report.html'>joint_tunnels/tunnel_report.html</a>.</div>")
    if meta.get("warnings"):
        h.append("<div class='note'><b>Warnings of this run</b><ul>" + "".join(f"<li>{html.escape(w)}</li>" for w in meta["warnings"]) + "</ul></div>")
    # ---- key metrics
    h.append("<h2>1 · Key descriptors</h2><div class='scroll'><table><thead><tr><th>Descriptor</th>" + "".join(f"<th>{b}</th>" for b in bones) + "</tr></thead><tbody>")
    no_macro = "Ma.V" not in S.columns or not float(pd.to_numeric(S["Ma.V"], errors="coerce").fillna(0).max()) > 0
    for grp, rows in ROWS:
        body = ""
        for key, label, kind in rows:
            if key not in S.columns or (no_macro and key in MACRO_ONLY):
                continue
            body += f"<tr><td>{label} <span class='sub'>[{key}]</span></td>" + "".join(f"<td>{_fmt(S.loc[b, key], kind, u)}</td>" for b in bones) + "</tr>"
        if body:
            h.append(f"<tr class='grp'><td colspan='{len(bones) + 1}'>{grp}</td></tr>{body}")
    h.append("</tbody></table></div><p class='sub'>Full table: <code>summary.csv</code>. Per-branch, per-node and per-pore tables are in <code>tables/</code>. "
             "Counts of openings and of small unconnected components depend on where the envelope closes the bone (<code>closing_radius</code>); "
             "compare them only between specimens analysed with identical settings.</p>")
    # ---- QC
    seg = meta.get("segmentation")
    if seg:
        h.append("<h2>2a · Bone segmentation from the CT scan</h2><p>The bone outline (orange) should follow the bright bone on every section, "
                 "thin trabeculae included, and should not include the sample holder. The threshold was computed from this scan: "
                 f"<b>{seg['threshold']:.5g}</b> ({html.escape(str(seg['method']))}), between the grey value of bone ({seg['mode_bone']:.5g}) and that of the "
                 f"material next to it ({seg.get('mode_adjacent', float('nan')):.5g}). Separability of the two: {seg['separability']:.2f} (1 = perfectly separated).</p>")
        if "segmentation_qc" in figs:
            h.append(_img(figs["segmentation_qc"]))
        nb = meta.get("bones", {})
        if nb.get("naming"):
            h.append(f"<p class='sub'>Bones found: {', '.join(nb.get('bones_found', nb.get('bones', [])))} · named {html.escape(str(nb['naming']))}"
                     + (f" · {len(nb['excluded_objects'])} low-density object(s) excluded (sample holder)" if nb.get("excluded_objects") else "") + "</p>")
    if meta.get("repaired_slices"):
        rs = ", ".join(str(r["first"]) if r["first"] == r["last"] else f"{r['first']}-{r['last']}" for r in meta["repaired_slices"])
        h.append(f"<div class='note'><b>Slices replaced.</b> Slice(s) {rs} of the stack did not belong to the scan (a placeholder image, "
                 "for example where a file could not be read) and were replaced from the neighbouring slices before the analysis. "
                 "The original file was not changed. Check the original images of this scan.</div>")
    if "bones" in figs:
        nb = meta.get("bones", {})
        k = nb.get("knee") or {}
        h.append("<h2>Bones found in the scan</h2><p>Each piece of bone in the scan and what it was taken for. Only the bones marked "
                 "\"analysed\" enter the results; the fibula, the patella and other small bones (fabellae, ossified menisci, fragments) are left out."
                 + (f" Names: {html.escape(str(nb.get('naming', '')))}." if nb.get("naming") else "")
                 + (f" The knee is bent by {k['flexion_deg']:.0f}\u00b0." if k.get("flexion_deg") is not None else "") + "</p>")
        h.append(_img(figs["bones"]))
    h.append("<h2>2 · Quality control of the pore-space segmentation</h2>")
    for k, f in figs.items():
        if k.startswith("qc_"):
            h.append(_img(f))
    if "pore_size_spectrum" in figs:
        h.append(_img(figs["pore_size_spectrum"]))
    qrows = []
    for q in meta["qc"]:
        qrows.append({"bone": q["bone"], f"macro threshold ({u})": q["macro_threshold_vox"] * cfg.voxel_size,
                      "macro void": q["macro_threshold_info"].get("method"), "void components": q.get("n_components"),
                      "bone specks removed (vox)": q.get("bone_speck_voxels_removed"), "film voxels removed": q.get("film_voxels"),
                      "noise pores removed": q.get("n_noise"), "surface-roughness pores removed": q.get("n_roughness"),
                      "skeleton twigs pruned": q.get("n_pruned_twigs"), "junction links merged": q.get("n_merged_junction_links"),
                      "virtual lids": len(q.get("virtual_lids", [])),
                      "closed at the scan edge": "yes" if q.get("scan_edge_closed") else "no",
                      "open end sealed": "yes" if q.get("open_end_sealed") else "no",
                      "pieces (2 = epiphysis joined)": q.get("pieces", 1),
                      "joint end": {1: "found", -1: "found", 0: "not defined"}[int(q["frame"].get("joint_sign", 0))],
                      "sectors": q["frame"].get("frame_quality", "scanner"),
                      "envelope growth at 1.5 × closing radius": q.get("envelope_growth"),
                      "elongation": q["frame"]["elongation"]})
    h.append(_table(pd.DataFrame(qrows)))
    # ---- 3D
    h.append("<h2>3 · Three-dimensional structure</h2>")
    if "network_3d_html" in figs:
        h.append("<p>Interactive scene: <a href='network_3d.html'>network_3d.html</a> (colour by diameter, orientation class, radial position or component). "
                 "It shows the whole centre-line of the pore network: the branches, and the short links inside wide junctions that connect them, "
                 "so a connected component is one connected object. VTK files for ParaView are in <code>vtk/</code>.</p>")
    for k in ("render_side", "render_oblique", "projection"):
        if k in figs:
            h.append(_img(figs[k]))
    # ---- figures
    for k, title in (("distributions", "4 · Size and shape distributions"), ("orientation", "5 · Orientation of the pore network"),
                     ("profiles", "6 · Spatial heterogeneity"), ("network", "7 · Network topology"), ("bootstrap_ci", "8 · Uncertainty of the single-volume estimates")):
        if k in figs:
            h.append(f"<h2>{title}</h2>{_img(figs[k])}")
    # ---- statistics
    if st:
        h.append("<h2>9 · Statistical tables</h2>")
        h.append("<div class='note'>Branches within one specimen are spatially correlated and share the same animal: p-values from branch-level "
                 "tests are descriptive only. Use effect sizes and bootstrap intervals here, and the cohort module for inference across specimens.</div>")
        for k, title in (("bootstrap_ci", "Block-bootstrap confidence intervals"), ("bone_comparison", "Between-bone comparison (effect sizes)"),
                         ("distribution_fits", "Distribution fits (ranked by AIC)"), ("orientation_tests", "Orientation: Bingham test of uniformity"),
                         ("descriptive", "Descriptive statistics of branch properties")):
            if k in st and len(st[k]):
                d = st[k]
                if k == "distribution_fits":
                    d = d[d.best]
                note = ""
                if k == "bone_comparison":
                    note = ("<p class='cols'><b>How to read this table.</b> Every row compares the branches of the pore network of two bones of this specimen "
                            "for one property (<i>variable</i>). <b>effect_size</b> is Cliff's delta: the chance that a branch of bone_a has a larger value than a "
                            "branch of bone_b, minus the reverse. 0 means no difference, +1 or -1 that all branches of one bone exceed all of the other. "
                            "<b>magnitude</b> gives its usual reading (below 0.147 negligible, below 0.33 small, below 0.474 medium, above that large). "
                            "<b>p_value</b> comes from a Mann-Whitney test and <b>p_holm</b> is the same after correction for the number of pairs of bones. "
                            "A bone has tens of thousands of branches, so p-values are tiny even for negligible differences: judge by the effect size. "
                            "The <b>Kruskal-Wallis</b> row tests all bones at once (effect size epsilon², 0 to 1); it does not belong to a pair of bones, so it has no bone_b, "
                            "no magnitude and no p_holm: these cells show a dash. With two bones it asks the same question as the Mann-Whitney row. "
                            "A dash is never a failed computation.</p>")
                h.append(f"<details {'open' if k == 'bootstrap_ci' else ''}><summary>{title}</summary>{note}{_table(d)}</details>")
    # ---- provenance
    h.append("<h2>10 · Provenance</h2><details><summary>Timing and memory</summary>" + _table(pd.DataFrame(meta["timing"]), maxrows=200) + "</details>")
    h.append("<details><summary>Configuration</summary><pre>" + html.escape("\n".join(f"{k}: {v}" for k, v in meta["config"].items())) + "</pre></details>")
    h.append("<details><summary>Software versions</summary><pre>" + html.escape("\n".join(f"{k}: {v}" for k, v in meta["versions"].items())) + "</pre></details>")
    h.append("</main></body></html>")
    (out / "report.html").write_text("".join(h), encoding="utf-8")
