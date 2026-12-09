"""Interactive 3D maps: regional results painted on the surface of the bones.

One self-contained HTML page.  The reader chooses the descriptor, what to
show (difference between the conditions, effect size, mean of a condition),
the depth zone, and whether to keep only the regions whose difference is
statistically supported.  Hovering over the bone gives the numbers of the
region under the pointer.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import regions as RG


def _round(a, nd=3):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(a, float)]


def _bone_payload(name, surf, frame, step, ns, vs):
    v = np.asarray(surf["verts"], float)
    f = np.asarray(surf["faces"])
    ax = np.floor(np.asarray(surf["joint_distance"], float) / step).astype(int)
    sec = RG.sector_index(surf["sector_angle"], ns)
    out = {"name": name, "x": _round(v[:, 2], 2), "y": _round(v[:, 1], 2), "z": _round(v[:, 0], 2),
           "i": f[:, 0].tolist(), "j": f[:, 1].tolist(), "k": f[:, 2].tolist(), "ax": ax.tolist(), "sec": sec.tolist(), "labels": []}
    if frame:
        o = np.asarray(frame["origin"], float) * vs
        e1, e2, e3 = (np.asarray(frame[k], float) for k in ("long_axis", "e2", "e3"))
        js = frame.get("joint_sign", 0)
        half = 0.5 * frame.get("axial_extent_vox", 0) * vs
        rad = float(np.percentile(np.linalg.norm((v - o) - ((v - o) @ e1)[:, None] * e1, axis=1), 90))
        near = o + js * e1 * half * 0.55 if js else o
        q = str(frame.get("frame_quality", ""))
        if q.startswith("anat"):
            marks = [("anterior", near + e2 * rad * 1.35), ("lateral", near + e3 * rad * 1.35), ("posterior", near - e2 * rad * 1.35), ("medial", near - e3 * rad * 1.35)]
        elif q.startswith("anterior"):
            marks = [("anterior", near + e2 * rad * 1.35)]
        else:
            marks = [("sector 1", near + e2 * rad * 1.35)]
        if js:
            marks.append((f"{name}: joint end", o + js * e1 * half * 1.12))
        out["labels"] = [{"text": t, "x": round(float(p[2]), 2), "y": round(float(p[1]), 2), "z": round(float(p[0]), 2)} for t, p in marks]
    return out


def _layers(tables: dict, fields, ns):
    """tables: zone -> DataFrame with columns bone, descriptor, ax, sector and the field columns."""
    out = {}
    for zone, t in tables.items():
        if t is None or not len(t):
            continue
        for (desc, bone), d in t.groupby(["descriptor", "bone"]):
            rec = out.setdefault(desc, {}).setdefault(zone, {})
            item = {"key": (d.ax.astype(int) * ns + d.sector.astype(int)).tolist()}
            for f in fields:
                if f in d:
                    item[f] = _round(d[f].values, 4)
            rec[bone] = item
    return out


def write(path, surfaces: dict, frames: dict, tables: dict, meta: dict):
    """``surfaces``: bone -> dict(verts, faces, joint_distance, sector_angle);
    ``frames``: bone -> frame record of run.json; ``tables``: zone ("all",
    "inner", "outer") -> regional results; ``meta``: mode ("compare" or
    "describe"), names of the conditions, units, grid."""
    from plotly.offline import get_plotlyjs
    ns, step, vs = int(meta["n_sectors"]), float(meta["step"]), float(meta["voxel_size"])
    compare = meta["mode"] == "compare"
    fields = ["diff_pct", "hedges_g", "mean_ref", "mean_other", "p", "p_fwe"] if compare else ["mean", "cv_pct", "sd"]
    layers = _layers(tables, fields, ns)
    data = {"meta": {**meta, "descriptors": {k: {"label": v[0], "meaning": v[3]} for k, v in RG.DESCRIPTORS.items() if k in layers}},
            "bones": [_bone_payload(b, s, frames.get(b), step, ns, vs) for b, s in surfaces.items()], "layers": layers}
    html = _TEMPLATE.replace("/*PLOTLY*/", get_plotlyjs()).replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
    html = html.replace("__TITLE__", meta.get("title", "Regional map"))
    Path(path).write_text(html, encoding="utf-8")
    return str(path)


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#191919;margin:0;background:#fafafa}
#wrap{max-width:1280px;margin:0 auto;padding:16px 20px}
h1{font-size:20px;margin:0 0 2px}.sub{color:#666;font-size:13px;margin-bottom:10px}
#controls{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end;background:#fff;border:1px solid #e3e3e3;padding:10px 14px}
#controls label{display:flex;flex-direction:column;font-size:12px;color:#555;gap:3px}
select{font:14px inherit;padding:4px 6px;min-width:190px}
#plot{height:700px;background:#fff;border:1px solid #e3e3e3;border-top:none}
#legend{display:flex;align-items:center;gap:10px;background:#fff;border:1px solid #e3e3e3;border-top:none;padding:8px 14px;font-size:13px;flex-wrap:wrap}
#bar{width:260px;height:14px;border:1px solid #bbb}
.chip{display:inline-block;width:14px;height:14px;background:#d4d4d4;border:1px solid #bbb;vertical-align:middle;margin-right:4px}
#explain{background:#fff7e0;border-left:3px solid #f2a600;padding:8px 12px;margin:10px 0;font-size:13px}
</style></head><body><div id="wrap">
<h1>__TITLE__</h1><div class="sub" id="subtitle"></div>
<div id="controls">
<label>Descriptor<select id="s_desc"></select></label>
<label>Show<select id="s_field"></select></label>
<label>Depth zone<select id="s_zone"></select></label>
<label id="l_sig">Regions<select id="s_sig">
<option value="all">all tested regions</option>
<option value="fwe">only differences significant after correction for multiple testing</option>
<option value="unc">differences with p &lt; 0.05 before correction (exploratory)</option></select></label>
</div>
<div id="plot"></div>
<div id="legend"><span id="lo"></span><canvas id="bar" width="260" height="14"></canvas><span id="hi"></span>
<span id="lname" style="margin-left:6px;font-weight:600"></span><span style="margin-left:18px"><span class="chip"></span><span id="greytext"></span></span></div>
<div id="explain"></div>
</div>
<script>/*PLOTLY*/</script>
<script>
const D = /*DATA*/;
const M = D.meta, NS = M.n_sectors, compare = M.mode === 'compare';
const FIELDS = compare ? [
  ['diff_pct', 'Difference: ' + M.other + ' relative to ' + M.ref + ' (%)', 'div'],
  ['hedges_g', 'Effect size (difference in units of the specimen-to-specimen spread)', 'div'],
  ['mean_ref', 'Mean of ' + M.ref, 'seq'], ['mean_other', 'Mean of ' + M.other, 'seq']] :
  [['mean', 'Mean of ' + M.ref, 'seq'], ['cv_pct', 'Variation between specimens (CV, %)', 'seq']];
const ZONES = [['all', 'full thickness'], ['outer', 'outer zone (within ' + M.shell_depth + ' ' + M.unit + ' of the surface)'], ['inner', 'inner zone (deeper)']];
const $ = id => document.getElementById(id);
function fill(sel, items) { sel.innerHTML = ''; items.forEach(([v, t]) => { const o = document.createElement('option'); o.value = v; o.textContent = t; sel.appendChild(o); }); }
fill($('s_desc'), Object.keys(D.layers).map(k => [k, M.descriptors[k].label]));
fill($('s_field'), FIELDS.map(f => [f[0], f[1]]));
if (!compare) $('l_sig').style.display = 'none';
$('subtitle').textContent = M.subtitle;
const GREY = [212, 212, 212];
const DIV = [[37, 125, 224], [247, 247, 247], [244, 114, 48]], SEQ = [[236, 243, 252], [37, 125, 224], [12, 52, 110]];
function lerp(stops, t) { t = Math.max(0, Math.min(1, t)); const n = stops.length - 1, i = Math.min(n - 1, Math.floor(t * n)), f = t * n - i;
  return stops[i].map((c, k) => Math.round(c + (stops[i + 1][k] - c) * f)); }
function fmt(v) { if (v === null || v === undefined || !isFinite(v)) return 'n/a'; const a = Math.abs(v); return a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toPrecision(2); }
function fmtp(p) { return p === null || p === undefined ? 'n/a' : (p < 0.001 ? '< 0.001' : p.toFixed(3)); }
function regionName(b, ax, sec) { const lo = ax * M.step, hi = (ax + 1) * M.step; return b + ' · ' + fmt(lo) + '–' + fmt(hi) + ' ' + M.unit + ' from the joint end · ' + M.sector_names[sec]; }
const traces = [];
D.bones.forEach(b => {
  traces.push({type: 'mesh3d', x: b.x, y: b.y, z: b.z, i: b.i, j: b.j, k: b.k, name: b.name, hoverinfo: 'text', text: b.x.map(() => ''),
    vertexcolor: b.x.map(() => 'rgb(212,212,212)'), flatshading: false, lighting: {ambient: 0.62, diffuse: 0.75, specular: 0.08, roughness: 0.9}, lightposition: {x: 2000, y: -3000, z: 4000}});
});
const lab = {type: 'scatter3d', mode: 'text', x: [], y: [], z: [], text: [], hoverinfo: 'skip', textfont: {size: 12, color: '#333'}, showlegend: false};
D.bones.forEach(b => b.labels.forEach(l => { lab.x.push(l.x); lab.y.push(l.y); lab.z.push(l.z); lab.text.push(l.text); }));
traces.push(lab);
const ax0 = {visible: false};
Plotly.newPlot('plot', traces, {margin: {l: 0, r: 0, t: 0, b: 0}, showlegend: false, paper_bgcolor: '#fff',
  scene: {aspectmode: 'data', xaxis: ax0, yaxis: ax0, zaxis: ax0, camera: {eye: {x: 0.2, y: -1.9, z: 0.5}}}}, {responsive: true, displaylogo: false});
function zonesFor(desc) { return ZONES.filter(z => D.layers[desc][z[0]]); }
function update() {
  const desc = $('s_desc').value, field = $('s_field').value, sig = compare ? $('s_sig').value : 'all';
  const zsel = $('s_zone'), prev = zsel.value; fill(zsel, zonesFor(desc)); if ([...zsel.options].some(o => o.value === prev)) zsel.value = prev;
  const zone = zsel.value, kind = FIELDS.find(f => f[0] === field)[2];
  const L = D.layers[desc][zone] || {};
  let vals = [];
  const per = D.bones.map(b => {
    const t = L[b.name]; if (!t) return null;
    const idx = new Map(); t.key.forEach((k, n) => idx.set(k, n));
    return {t, idx};
  });
  per.forEach(p => { if (p && p.t[field]) p.t[field].forEach((v, n) => {
    if (v === null) return; if (sig === 'fwe' && !(p.t.p_fwe[n] < 0.05)) return; if (sig === 'unc' && !(p.t.p[n] < 0.05)) return; vals.push(v); }); });
  let lo = 0, hi = 1;
  if (vals.length) { const s = vals.slice().sort((a, b) => a - b), q = f => s[Math.min(s.length - 1, Math.max(0, Math.round(f * (s.length - 1))))];
    if (kind === 'div') { hi = Math.max(Math.abs(q(0.02)), Math.abs(q(0.98)), 1e-9); lo = -hi; } else { lo = q(0.02); hi = q(0.98); if (hi <= lo) hi = lo + 1e-9; } }
  const stops = kind === 'div' ? DIV : SEQ;
  D.bones.forEach((b, bi) => {
    const p = per[bi], col = new Array(b.x.length), txt = new Array(b.x.length);
    for (let v = 0; v < b.x.length; v++) {
      let c = GREY, tx = b.name + ' · not tested here (outside the part present in all specimens)';
      if (p) { const n = p.idx.get(b.ax[v] * NS + b.sec[v]);
        if (n !== undefined) { const val = p.t[field] ? p.t[field][n] : null;
          let keep = val !== null; if (sig === 'fwe') keep = keep && p.t.p_fwe[n] < 0.05; if (sig === 'unc') keep = keep && p.t.p[n] < 0.05;
          if (keep) c = lerp(stops, (val - lo) / (hi - lo));
          tx = regionName(b.name, b.ax[v], b.sec[v]) + '<br>' + M.descriptors[desc].label;
          if (compare) tx += '<br>' + M.ref + ': ' + fmt(p.t.mean_ref[n]) + ' · ' + M.other + ': ' + fmt(p.t.mean_other[n]) +
            '<br>difference ' + (p.t.diff_pct[n] > 0 ? '+' : '') + fmt(p.t.diff_pct[n]) + ' % · effect size ' + fmt(p.t.hedges_g[n]) +
            '<br>p = ' + fmtp(p.t.p[n]) + ' · corrected p = ' + fmtp(p.t.p_fwe[n]);
          else tx += '<br>mean ' + fmt(p.t.mean[n]) + ' · variation between specimens ' + fmt(p.t.cv_pct[n]) + ' %';
        } }
      col[v] = 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')'; txt[v] = tx;
    }
    Plotly.restyle('plot', {vertexcolor: [col], text: [txt]}, [bi]);
  });
  const cv = $('bar'), g = cv.getContext('2d'); for (let x = 0; x < cv.width; x++) { const c = lerp(stops, x / (cv.width - 1)); g.fillStyle = 'rgb(' + c + ')'; g.fillRect(x, 0, 1, cv.height); }
  const unit = (field.startsWith('mean') && M.units[desc]) ? ' ' + M.units[desc] : (field === 'diff_pct' || field === 'cv_pct' ? ' %' : '');
  $('lo').textContent = fmt(lo) + unit; $('hi').textContent = fmt(hi) + unit; $('lname').textContent = FIELDS.find(f => f[0] === field)[1];
  $('greytext').textContent = sig === 'all' ? 'grey: not tested (not present in all specimens)' : 'grey: not tested, or difference not significant by the chosen criterion';
  let e = '<b>' + M.descriptors[desc].label + '</b>: ' + M.descriptors[desc].meaning + '. ';
  if (compare) e += (kind === 'div' ? 'Orange: higher in ' + M.other + ' than in ' + M.ref + '; blue: lower. ' : '') +
    'Each patch is one region (' + M.step + ' ' + M.unit + ' along the bone × one of ' + NS + ' sectors around it). ' + M.note;
  else e += 'Each patch is one region (' + M.step + ' ' + M.unit + ' along the bone × one of ' + NS + ' sectors around it). ' + M.note;
  $('explain').innerHTML = e;
}
['s_desc', 's_field', 's_zone', 's_sig'].forEach(id => $(id).addEventListener('change', update));
update();
</script></body></html>
"""


def load_surfaces(output_dir, bones):
    """Surface canvases and frames of one analysed specimen."""
    d = Path(output_dir)
    meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
    frames = {q["bone"]: q.get("frame", {}) for q in meta.get("qc", [])}
    surf = {}
    for b in bones:
        f = d / "network" / f"{b}_surface_regions.npz"
        if f.exists():
            z = np.load(f)
            surf[b] = {k: z[k] for k in z.files}
    return surf, frames, meta


def zone_tables(map_all: pd.DataFrame, map_zone: pd.DataFrame):
    out = {"all": map_all}
    if map_zone is not None and len(map_zone):
        for z in ("outer", "inner"):
            out[z] = map_zone[map_zone.zone == z]
    return out
