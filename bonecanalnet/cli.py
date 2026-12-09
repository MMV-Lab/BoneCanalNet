"""Command line interface.

  bonecanalnet study    manifest.csv -o study/ -c config.yaml --group condition
                        (raw CT or segmentations -> every specimen -> each condition -> comparison)
  bonecanalnet describe study/manifest_analysed.csv -o study/ --group condition    (one report per condition)
  bonecanalnet compare  study/manifest_analysed.csv -o study/comparison --group condition
  bonecanalnet segment  ct_volume.tif -o seg/      (bone mask from a raw CT scan, with QC figure)
  bonecanalnet run      volume.tif  -o out/  [-c config.yaml] [--voxel-size 3.2 --unit um]
  bonecanalnet batch    manifest.csv -o out_root/ [-c config.yaml] [--jobs 2]
  bonecanalnet cohort   manifest.csv -o cohort_out/ [--group group] [--allow-missing]
  bonecanalnet evaluate out/ pores.tif          (validation against a reference pore segmentation)
  bonecanalnet phantom  -o data/ [--shape 832 413 360]
  bonecanalnet validate out/ truth.json         (phantom ground truth)
  bonecanalnet gpu-check [--gpus 0,1]           (do the GPUs of this machine reproduce the CPU results?)

GPU: `--device gpu` (or `device: gpu` in the YAML).  `study` and `batch` analyse
every specimen in a process of its own and use all GPUs (`--gpus all`), one
specimen per GPU at a time with `--jobs <number of GPUs>`.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd


def _cfg(args):
    from .config import Config
    cfg = Config.from_yaml(args.config) if getattr(args, "config", None) else Config()
    for k in ("voxel_size", "unit", "device", "threads", "downsample", "analysis"):
        v = getattr(args, k, None)
        if v is not None:
            setattr(cfg, k, v)
    for kv in getattr(args, "set", None) or []:
        import yaml
        k, v = kv.split("=", 1)
        if not hasattr(cfg, k):
            sys.exit(f"unknown config key: {k}")
        setattr(cfg, k, yaml.safe_load(v))
    return cfg


def _run_one(job):
    """Analyse one specimen of a batch; never raises (a failed specimen must
    not stop the others).  Returns (specimen, status, message, bones)."""
    from .pipeline import run
    from .config import Config
    vol, out, cfgd, spec = job
    try:
        s = run(vol, out, Config.from_dict(cfgd), specimen=spec)
        try:
            (__import__("pathlib").Path(out) / "FAILED.txt").unlink()      # from an earlier attempt
        except OSError:
            pass
        return spec, "ok", "", ";".join(b for b in s.bone if b != "all")
    except Exception as e:
        import traceback
        from pathlib import Path as _P
        _P(out).mkdir(parents=True, exist_ok=True)
        (_P(out) / "FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return spec, "failed", f"{type(e).__name__}: {e}"[:300], ""


def main(argv=None):
    p = argparse.ArgumentParser(prog="bonecanalnet", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(a):
        a.add_argument("-c", "--config", help="YAML configuration file")
        a.add_argument("--voxel-size", dest="voxel_size", type=float)
        a.add_argument("--unit")
        a.add_argument("--device", choices=["auto", "cpu", "gpu"])
        a.add_argument("--gpus", help='GPUs to use: "all" (default), one number, or a list like 0,2')
        a.add_argument("--threads", type=int)
        a.add_argument("--downsample", type=int)
        a.add_argument("--analysis", choices=["full", "joint_tunnels", "tunnels"],
                       help="full (default): the whole pore network | joint_tunnels: the same analysis and reports, on the tunnels at the joint only | "
                            "tunnels: only the tunnel tables, without morphometry, network and regional maps")
        a.add_argument("--set", action="append", metavar="KEY=VALUE", help="override any config key")
        a.add_argument("-v", "--verbose", action="store_true")

    a = sub.add_parser("run", help="analyse one volume")
    a.add_argument("volume"); a.add_argument("-o", "--out", required=True); a.add_argument("--specimen"); common(a)
    a = sub.add_parser("batch", help="analyse all volumes of a manifest (columns: specimen, volume, group, ...)")
    a.add_argument("manifest"); a.add_argument("-o", "--out", required=True); a.add_argument("--jobs", type=int, default=1); common(a)
    a = sub.add_parser("cohort", help="group statistics over analysed specimens")
    a.add_argument("manifest"); a.add_argument("-o", "--out", required=True); a.add_argument("--group", default="group")
    a.add_argument("--allow-missing", action="store_true",
                   help="compare only the bones present in every specimen instead of stopping")
    a = sub.add_parser("study", help="whole study: analyse every volume, characterise each condition, compare the conditions")
    a.add_argument("manifest", help="CSV with the columns specimen, volume and the grouping column")
    a.add_argument("-o", "--out", required=True); a.add_argument("--group", default="group", help="column that holds the condition")
    a.add_argument("--reference", help="condition used as reference (default: the first in the manifest)"); a.add_argument("--versus")
    a.add_argument("--jobs", type=int, default=1); a.add_argument("--equivalence", type=float, default=10.0, metavar="PCT",
                                                                  help="margin (percent of the reference mean) within which conditions count as similar")
    a.add_argument("--allow-missing", action="store_true"); a.add_argument("--no-resume", action="store_true", help="repeat analyses that already exist")
    common(a)
    a = sub.add_parser("describe", help="characterise each condition of analysed specimens")
    a.add_argument("manifest"); a.add_argument("-o", "--out", required=True); a.add_argument("--group", default="group")
    a.add_argument("--condition", action="append", help="only this condition (repeatable)"); a.add_argument("--allow-missing", action="store_true")
    a = sub.add_parser("compare", help="compare two conditions of analysed specimens, with regional statistics and a 3D map")
    a.add_argument("manifest"); a.add_argument("-o", "--out", required=True); a.add_argument("--group", default="group")
    a.add_argument("--reference"); a.add_argument("--versus"); a.add_argument("--equivalence", type=float, default=10.0, metavar="PCT")
    a.add_argument("--allow-missing", action="store_true")
    a = sub.add_parser("segment", help="segment bone in a raw CT volume (automatic threshold) and write the mask with a QC figure")
    a.add_argument("volume"); a.add_argument("-o", "--out", required=True); common(a)
    a = sub.add_parser("evaluate", help="compare a finished run with a reference pore segmentation")
    a.add_argument("out", help="output folder of `bonecanalnet run`"); a.add_argument("pores", help="reference pore volume")
    a.add_argument("--bone", help="bone volume (default: the input recorded in run.json)")
    a.add_argument("--skip-reference-analysis", action="store_true",
                   help="do not run the reference-mode analysis (faster); an earlier one in the output folder is re-used")
    a = sub.add_parser("phantom", help="write a synthetic test volume with ground truth")
    a.add_argument("-o", "--out", required=True); a.add_argument("--shape", type=int, nargs=3, default=[832, 413, 360])
    a.add_argument("--seed", type=int, default=0); a.add_argument("--name", default="phantom")
    a = sub.add_parser("validate", help="compare a phantom run with its ground truth")
    a.add_argument("out"); a.add_argument("truth")
    a = sub.add_parser("gpu-check", help="test every GPU of this machine: same results as the CPU? (takes a few minutes)")
    a.add_argument("--gpus", default="all", help='"all" (default), one number, or a list like 0,2')
    a.add_argument("--size", type=int, default=400, help="side of the test block in voxels (default 400)")
    a.add_argument("-o", "--out", help="write the details to this JSON file")
    a.add_argument("--simulate", action="store_true", help="run the check on a simulated GPU (tests the program, not your hardware)")
    a = sub.add_parser("tunnels", help="joint tunnels: channels that enter a bone through its surface at the joint, found in the results of analysed "
                                       "specimens (one specimen or a whole study); the main analysis is not changed")
    a.add_argument("folder", help="result folder of one specimen (with run.json), or of a study (with manifest_analysed.csv)")
    a.add_argument("-c", "--config", help="settings file with the tunnel_* settings (default: those stored with each specimen)")
    a.add_argument("--region-length", nargs="+", metavar="BONE=LENGTH", help="joint region: distance from the joint end, e.g. femur=1200 tibia=600, or one number for all bones")
    a.add_argument("--max-length", help="how far an entry is followed (default 4 x closing_radius)")
    a.add_argument("--end-factor", type=float, help="the entry ends where its cross-section exceeds this many times the narrowest one (default 2)")
    a.add_argument("--widening-factor", type=float, help="... provided it goes on to reach this many times the narrowest one (default 4)")
    a.add_argument("--min-diameter", help="narrowest cross-section that counts as resolved (default: min_pore_diameter)")
    a.add_argument("--min-aspect", type=float, help="a tunnel is at least this many times as long as wide; shorter entries are windows (default 1)")
    a.add_argument("--no-blind", action="store_true", help="do not count the channels that end in bone (blind tunnels); by default they are counted separately")
    a.add_argument("--marked", help="one specimen only: label volume of tunnels marked by hand, compared with what is found")
    a.add_argument("--group", default="condition", help="study: column of the manifest that holds the condition (default: condition)")
    a.add_argument("--reference", help="study: reference condition"); a.add_argument("--versus", help="study: condition compared with the reference")
    a.add_argument("--equivalence", type=float, default=10.0, metavar="PCT")
    a.add_argument("--force", action="store_true", help="study: repeat specimens whose tunnels were already computed with these settings")
    sub.add_parser("docs", help="write the browser versions of METHODS.md and README.md again (docs/METHODS.html, docs/README.html), after the documents were edited")
    a = sub.add_parser("view", help="write the 3D scene (network_3d.html) and VTK files of analysed specimens again, from their tables; "
                                    "nothing is computed anew")
    a.add_argument("folder", help="folder of one specimen, or of a study (all its specimens)")
    a.add_argument("--no-vtk", action="store_true", help="only the interactive scene")
    a.add_argument("--max-points", type=int, help="points drawn in the scene (default: scene_max_points of the analysis)")
    args = p.parse_args(argv)
    lg = logging.getLogger("bonecanalnet")
    if not lg.handlers:
        hd = logging.StreamHandler()
        hd.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))
        lg.addHandler(hd)
        lg.setLevel(logging.INFO)
        lg.propagate = False
    for noisy in ("porespy", "numba", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.cmd == "gpu-check":
        from . import gpu as G
        r = G.check(args.gpus, size=args.size, simulate=args.simulate, out=args.out)
        sys.exit(0 if r["ok"] else 1)
    if args.cmd == "tunnels":
        from . import tunnels as TU
        from .config import Config
        over = TU.overrides_from(Config.from_yaml(args.config)) if args.config else {}
        if args.region_length:
            try:
                rl = {k: float(v) if not str(v).endswith("vox") else v for k, v in (x.split("=", 1) for x in args.region_length if "=" in x)}
                if not rl:
                    rl = float(args.region_length[0]) if not args.region_length[0].endswith("vox") else args.region_length[0]
            except ValueError:
                sys.exit("--region-length: give one number, or pairs like femur=1200 tibia=600")
            over["region_length"] = rl
        for k in ("max_length", "end_factor", "widening_factor", "min_diameter", "min_aspect"):
            v = getattr(args, k)
            if v is not None:
                over[k] = float(v) if isinstance(v, str) and not v.endswith("vox") else v
        if args.no_blind:
            over["include_blind"] = False
        try:
            r = TU.run(args.folder, marked=args.marked, group=args.group, ref=args.reference, other=args.versus, margin_pct=args.equivalence, force=args.force, **over)
        except (ValueError, FileNotFoundError) as e:
            sys.exit(str(e))
        if "table" in r:
            print(r["summary"].set_index("bone")[["n_tunnels", "n_windows", "n_blind_tunnels", "region_area", "tunnels_per_area", "throat_diameter_median", "length_median"]].round(2).to_string())
            print(f"report: {r['out'] / 'tunnel_report.html'}\n3D:     {r['out'] / 'tunnels_3d.html'}")
        else:
            if r.get("tests") is not None and len(r["tests"]):
                print(r["tests"][["bone", "label", "diff_pct", "ci_lo_pct", "ci_hi_pct", "p", "q_fdr", "verdict"]].round(3).to_string(index=False))
            for lv, f in (r.get("condition_reports") or {}).items():
                print(f"condition {lv}: {f}")
            print(f"report: {r.get('report')}\n3D map: {r.get('map_3d')}\ntables: {r['out']}")
        return
    if args.cmd == "docs":
        from .report import build_docs
        for f in build_docs():
            print(f)
        return
    if args.cmd == "view":
        from . import viz3d as V3
        done = V3.rebuild_views(args.folder, vtk=not args.no_vtk, max_points=args.max_points)
        print(f"{len(done)} scene(s) written" + (":" if done else ""))
        for f in done:
            print("  " + f)
        return
    if args.cmd == "run":
        from .pipeline import run
        cfg = _cfg(args)
        if getattr(args, "gpus", None) and str(args.gpus).lower() != "all":
            cfg.gpu_id = int(str(args.gpus).split(",")[0])
        try:
            s = run(args.volume, args.out, cfg, specimen=args.specimen)
        except ValueError as e:
            sys.exit(str(e))
        if str(cfg.analysis).lower() == "tunnels":
            t = pd.read_csv(Path(args.out) / "joint_tunnels" / "tunnel_summary.csv")
            print(t.set_index("bone")[["n_tunnels", "n_windows", "n_blind_tunnels", "region_area", "tunnels_per_area", "throat_diameter_median", "length_median"]].round(2).to_string())
            print(f"report: {Path(args.out) / 'joint_tunnels' / 'tunnel_report.html'}")
        else:
            print(s.set_index("bone").T.to_string())
    elif args.cmd == "batch":
        man = pd.read_csv(args.manifest)
        missing = [c for c in ("specimen", "volume") if c not in man.columns]
        if missing:
            sys.exit(f"manifest lacks column(s) {missing}; needed: specimen, volume (+ group and covariates)")
        if man.specimen.duplicated().any():
            sys.exit("duplicate specimen names in the manifest: " + ", ".join(map(str, man.specimen[man.specimen.duplicated()])))
        cfg = _cfg(args)
        root = Path(args.out)
        root.mkdir(parents=True, exist_ok=True)
        base = Path(args.manifest).parent
        vols = [str(v) if Path(str(v)).is_absolute() or Path(str(v)).exists() else str(base / str(v)) for v in man.volume]
        jobs = [(v, str(root / str(sp)), cfg.to_dict(), str(sp)) for v, sp in zip(vols, man.specimen)]
        from . import parallel as PA, gpu as G
        gpu_ids = [g["id"] for g in G.select(args.gpus or "all")] if str(cfg.device).lower() != "cpu" else []
        if gpu_ids:
            jobs = [(j[0], j[1], dict(j[2], gpu_id=None), j[3]) for j in jobs]
        def on_event(kind, info):
            if kind == "start":
                lg.info("specimen %s: started%s", info["specimen"], "" if info.get("gpu") is None else f" on GPU {info['gpu']}")
            elif kind == "done":
                lg.info("specimen %s: %s %s", info["specimen"], info["result"][1], info["result"][2])
        res = PA.run_jobs(jobs, args.jobs, gpu_ids, quiet=True, on_event=on_event)   # the steps of each specimen are in its run.log; every specimen in a process of its own, one GPU per worker
        man["output_dir"] = [j[1] for j in jobs]
        man["status"] = [r[1] for r in res]
        man["message"] = [r[2] for r in res]
        man["bones"] = [r[3] for r in res]
        man.to_csv(root / "manifest_analysed.csv", index=False)
        cfg.to_yaml(root / "config_used.yaml")
        for sp, st, msg, bones in res:
            print(f"{sp}: {st}" + (f" ({bones})" if bones else "") + (f" - {msg}" if msg else ""))
        ok = man[man.status == "ok"]
        if ok.bones.nunique() > 1:
            print("WARNING: the specimens do not all contain the same bones - check `n_bones` / `bone_names`; "
                  "`bonecanalnet cohort` will refuse to compare them unless --allow-missing is given.")
        print("manifest for the cohort step:", root / "manifest_analysed.csv")
    elif args.cmd == "study":
        from .study import run_study
        try:
            r = run_study(args.manifest, args.out, _cfg(args), args.group, args.reference, args.versus, args.jobs,
                          args.equivalence, args.allow_missing, resume=not args.no_resume, gpus=args.gpus, quiet=True)
        except (ValueError, RuntimeError) as e:
            sys.exit(f"study stopped: {e}")
        root = Path(args.out)
        if r.get("tunnels_only"):
            from . import tunnels as TU
            try:
                tr = TU.run_study(root, group=args.group, ref=args.reference, other=args.versus, margin_pct=args.equivalence)
            except (ValueError, FileNotFoundError) as e:
                sys.exit(f"joint tunnels stopped: {e}")
            print(f"\nJoint tunnels only (analysis: tunnels)\n  comparison -> {tr.get('report')}\n  tables     -> {tr['out']}")
            return
        print("\nReports:")
        for lv in r["describe"]:
            print("  condition", lv, "->", root / ("condition_" + "".join(c if c.isalnum() else "_" for c in str(lv))) / "condition_report.html")
        if "compare" in r:
            print("  comparison ->", root / "comparison" / "comparison_report.html")
            print("  3D map     ->", root / "comparison" / "difference_map_3d.html")
        elif "compare_error" in r:
            print("  no comparison:", r["compare_error"])
    elif args.cmd == "describe":
        from .study import describe
        try:
            d = describe(args.manifest, args.out, args.group, args.condition, args.allow_missing)
        except ValueError as e:
            sys.exit(f"stopped: {e}")
        print("conditions described:", ", ".join(d))
    elif args.cmd == "compare":
        from .study import compare
        try:
            r = compare(args.manifest, args.out, args.group, args.reference, args.versus, args.equivalence, args.allow_missing)
        except ValueError as e:
            sys.exit(f"comparison stopped: {e}")
        t = r["tests"]
        if len(t):
            print(t[t.metric.isin(["BV/TV", "Po.Dm_mean", "B.Th_mean", "Conn.D", "B.Conn.D"])][["bone", "label", "diff_pct", "ci_lo_pct", "ci_hi_pct", "p", "q_fdr", "verdict"]].to_string(index=False))
        print("report:", Path(args.out) / "comparison_report.html")
    elif args.cmd == "segment":
        import json
        import numpy as np
        from . import ctseg
        from .io import save_tiff
        cfg = _cfg(args)
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        vol = ctseg.load_grey(args.volume, cfg)
        mask, aux, info = ctseg.segment(vol, cfg, out)
        ctseg.qc_figure(vol, mask, info, out / "segmentation_qc.png")
        info.pop("_hist", None)
        save_tiff(out / "bone_mask.tif", np.asarray(mask), cfg.voxel_size, cfg.unit)
        (out / "segmentation.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        del mask
        try:
            Path(aux["mask_path"]).unlink()
        except OSError:
            pass
        print(json.dumps({k: v for k, v in info.items() if not isinstance(v, list)}, indent=1))
        print("mask:", out / "bone_mask.tif", "| check:", out / "segmentation_qc.png")
    elif args.cmd == "cohort":
        from .cohort import run
        try:
            r = run(args.manifest, args.out, args.group, allow_missing=args.allow_missing)
        except ValueError as e:
            sys.exit(f"cohort analysis stopped: {e}")
        t = r["tests"]
        if len(t):
            whole = "all" if (t.bone == "all").any() else t.bone.iloc[0]
            print(t[t.bone == whole].sort_values("p").head(20).to_string())
    elif args.cmd == "evaluate":
        from .evaluate import run
        r = run(args.out, args.pores, args.bone, reference_analysis=not args.skip_reference_analysis)
        print(r["voxel"].drop(columns=["iou"]).to_string())
        if len(r["descriptors"]):
            d = r["descriptors"]
            print(d[d.bone == d.bone.iloc[-1]][["descriptor", "pipeline", "reference", "difference_pct"]].to_string())
        print("report:", Path(args.out) / "evaluation" / "evaluation.html")
    elif args.cmd == "phantom":
        from .phantom import make_phantom, PhantomParams
        make_phantom(PhantomParams(shape=tuple(args.shape), seed=args.seed), args.out, args.name)
        print("written to", args.out)
    elif args.cmd == "validate":
        from .validate import compare
        print(compare(args.out, args.truth).to_string())


if __name__ == "__main__":
    main()
