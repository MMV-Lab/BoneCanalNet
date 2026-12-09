"""Compare pipeline output with the phantom ground truth (reported in voxels)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile


def compare(out_dir, truth_json, truth_labels=None) -> pd.DataFrame:
    out_dir = Path(out_dir)
    truth = json.loads(Path(truth_json).read_text(encoding="utf-8"))["bones"]
    S = pd.read_csv(out_dir / "summary.csv").set_index("bone")
    br = pd.read_csv(out_dir / "tables" / "branches.csv")
    rows = []
    vs = float(S.voxel_size.iloc[0]) if "voxel_size" in S else 1.0   # truth is in voxels
    for col, p in (("BV", 3), ("Ma.V", 3), ("Po.V", 3), ("Cl.V", 3), ("Po.Le_total", 1)):
        S[col] = S[col] / vs ** p
    br["diameter"] = br["diameter"] / vs

    def add(bone, name, got, exp, kind="rel"):
        err = (got - exp) / exp * 100 if (kind == "rel" and exp) else got - exp
        rows.append({"bone": bone, "quantity": name, "pipeline": got, "truth": exp,
                     "error": err, "error_unit": "%" if kind == "rel" else "abs"})

    for b, t in truth.items():
        if b not in S.index:
            continue
        s = S.loc[b]
        d = br[br.bone == b]
        v = t["volumes"]
        add(b, "bone volume BV", s["BV"], v["bone"])
        add(b, "marrow volume Ma.V", s["Ma.V"], v["marrow"])
        add(b, "canal volume Po.V", s["Po.V"], v["canal"])
        add(b, "lacunar volume Cl.V", s["Cl.V"], v["lacunae"])
        add(b, "number of lacunae", s["N.Cl"], t["n_lacunae"], "abs")
        add(b, "total canal length", s["Po.Le_total"], t["total_length"])
        L = t["length"]
        tot = sum(L.values())
        add(b, "longitudinal length fraction", s["orient_frac_longitudinal"], L["long"] / tot, "abs")
        add(b, "circumferential length fraction", s["orient_frac_circumferential"], L["circ"] / tot, "abs")
        add(b, "radial length fraction", s["orient_frac_radial"], L["rad"] / tot, "abs")
        r = t["radii"]
        for cls, key in (("longitudinal", "long"), ("circumferential", "circ"), ("radial", "rad")):
            dd = d[(d.orientation == cls) & (d[f"frac_{cls}"] > 0.9)]
            if len(dd):
                add(b, f"diameter of {cls} canals", float(np.average(dd.diameter, weights=dd.length)), 2 * r[key])
        add(b, "network components", s["N.network_components"], t["n_components"], "abs")
        add(b, "independent loops (graph)", s["N.loops"], t["n_loops"], "abs")
        add(b, "independent loops (voxel b1)", s["Po.b1"], t["n_loops"], "abs")
        add(b, "junctions", s["N.junctions"], t["n_junctions"], "abs")
        add(b, "branches", s["N.branches"], t["n_branches_contracted"], "abs")
        add(b, "endosteal openings", s["N.openings_endosteal"], t["n_endosteal_openings"], "abs")
        add(b, "periosteal openings", s["N.openings_periosteal"], t["n_periosteal_openings"], "abs")
        add(b, "transcortical components", s["N.transcortical_components"], t["n_transcortical_components"], "abs")
        if truth_labels is not None:
            lab = tifffile.imread(out_dir / "labels" / f"{b}_compartments.tif")
            bb = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))["qc"]
            bb = next(q for q in bb if q["bone"] == b)["bbox"]
            g = truth_labels[tuple(slice(a, c) for a, c in bb)]
            g = np.where(g // 16 == t["index"], g % 16, 0)
            for k, nm in ((2, "macro void"), (3, "canal"), (4, "lacunae")):
                a_, b_ = lab == k, g == k
                add(b, f"Dice {nm}", 2 * (a_ & b_).sum() / max(a_.sum() + b_.sum(), 1), 1.0, "abs")
    return pd.DataFrame(rows)
