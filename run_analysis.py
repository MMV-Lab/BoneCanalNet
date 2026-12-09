"""Run a whole study: every scan of every condition, then the characterisation of
each condition and the comparison between the conditions.

    python run_analysis.py

Edit the SETTINGS block below.  The console shows progress bars only; everything
else goes to <OUTPUT>/run_analysis.log (and to a run.log in each specimen folder).
Scans that were already analysed with the same settings and program version are
not repeated, so the script can be stopped and started again, or re-run after
adding scans.

GPU.  With DEVICE = "gpu" every scan is analysed in a process of its own that is
bound to one GPU; the process ends with the scan, which gives all GPU memory back.
On a machine with several GPUs the scans are spread over them (GPUS, JOBS).  The
GPU may be shared with other programs: the analysis sizes its work from the GPU
memory that is free at that moment.  Check the machine once with

    bonecanalnet gpu-check
"""
from __future__ import annotations

import logging
import re
import sys
import time
import warnings
from pathlib import Path

# =================================== SETTINGS ===================================
# One folder per condition; each folder holds the scans (TIFF stacks) of that condition.
CONDITIONS = {
    "condition1": "/path/to/folder/cindition1/.tiff/files",
    "condition2":     "/path/to/folder/cindition12/.tiff/files",
}
REFERENCE = "condition1"       # the other condition is described relative to this one
CONFIG = "./configs/murine_knee.yaml"                 # settings of the analysis (one file for the whole study)
OUTPUT = "./Results/my_folder_name"                    # results; a local disk is much faster than a network share
SCRATCH = None              # folder on a fast local disk for temporary files (None: inside OUTPUT); ~30 GB per parallel job

DEVICE = "gpu"              # "gpu": use the GPU(s), stop if none works | "auto": GPU if there is one, else CPU | "cpu".  Overrides the yaml.
GPUS = "all"               # which GPUs: "all", one number (0), or a list ([0, 2, 3]) - numbers as shown by nvidia-smi
JOBS = "auto"               # scans analysed at the same time. "auto": one per GPU (1 on the CPU).  Each scan needs
                            # memory of its own (about 8x the size of its TIFF file) and shares the processor cores.

PATTERNS = ("*.tif", "*.tiff")                       # files taken from each condition folder
ONLY_FIRST = None           # e.g. 1: analyse only the first scan of each condition (quick check of the settings)
EQUIVALENCE_MARGIN = 10.0   # percent: conditions count as "similar" if shown to differ by less than this

ANALYSIS = "full"           # WHAT THE ANALYSIS IS RUN ON.  Every choice needs an OUTPUT folder of its own.
                            # "full":          the whole pore network of every bone: specimen reports, condition reports, comparison.
                            # "joint_tunnels": the SAME analysis and the SAME reports, but the pore space and the network are only the
                            #                  tunnels that enter the bones through their surface at the joint (their entries, as the
                            #                  tunnel analysis delimits them).  Needs tunnel_region_length in the CONFIG file.
                            # "tunnels":       no network analysis at all: only the tables, label volumes and comparison of the tunnels
                            #                  themselves (the JOINT_TUNNELS step below), in about half the time per scan.
JOINT_TUNNELS = True        # after the analysis above, which stays as it is: find the channels that enter the bones through their surface
                            # at the joint and measure their entries, for every specimen (tunnel_report.html, tunnels_3d.html), for every
                            # condition (tunnel_condition_report.html) and between the conditions (tunnel_comparison.html with the map of
                            # where the tunnels are, tunnel_difference_map_3d.html).  METHODS.md, section 9.  It needs
                            # tunnel_region_length in the CONFIG file and reads the results of the scans; no scan is analysed again.
# ================================================================================


def specimen_name(path: Path) -> str:
    """Folder-safe specimen name from a file name."""
    return re.sub(r"[^0-9A-Za-z._-]+", "_", path.stem).strip("_")


def collect(conditions: dict) -> list:
    rows, seen = [], {}
    for cond, folder in conditions.items():
        folder = Path(folder)
        if not folder.is_dir():
            sys.exit(f"Folder of condition '{cond}' not found: {folder}")
        files = sorted({f for pat in PATTERNS for f in folder.glob(pat)})
        if ONLY_FIRST:
            files = files[:int(ONLY_FIRST)]
        if not files:
            sys.exit(f"No scans ({', '.join(PATTERNS)}) in {folder}")
        for f in files:
            name = specimen_name(f)
            if name in seen:
                sys.exit(f"Two scans give the same specimen name '{name}':\n  {seen[name]}\n  {f}")
            seen[name] = f
            rows.append({"specimen": name, "volume": str(f), "condition": cond})
    return rows


def short(name: str, n: int = 16) -> str:
    return name if len(name) <= n else ".." + name[-(n - 2):]


def pick_gpus(device: str, say):
    """The GPUs to use ([] = CPU).  Stops with a clear message if DEVICE = "gpu" and none works."""
    if device == "cpu":
        return []
    from bonecanalnet import gpu as G
    pr = G.probe()
    if not pr.get("ok"):
        why = pr.get("error") or "no CUDA GPU answered"
        if device == "gpu":
            sys.exit(f"DEVICE = \"gpu\", but no GPU can be used: {why}\n"
                     "  - is CuPy installed for your CUDA version?  (pip install cupy-cuda12x)\n"
                     "  - run  bonecanalnet gpu-check  for details, or set DEVICE = \"auto\" / \"cpu\"")
        say(f"no usable GPU ({why}) - the analysis runs on the CPU")
        return []
    try:
        gpus = G.select(GPUS)
    except ValueError as e:
        sys.exit(f"GPUS = {GPUS!r}: {e}")
    for g in gpus:
        used = g["total_gb"] - g["free_gb"]
        note = f"   <- {used:.0f} GB in use by other programs; the analysis works with what is free" if used > 2 else ""
        say(f"GPU {g['id']}: {g['name']}, {g['free_gb']:.1f} of {g['total_gb']:.1f} GB free{note}")
    return gpus


def main():
    import pandas as pd
    from tqdm import tqdm
    from bonecanalnet import __version__
    from bonecanalnet.config import Config
    from bonecanalnet.study import run_study

    out = Path(OUTPUT)
    out.mkdir(parents=True, exist_ok=True)
    rows = collect(CONDITIONS)
    manifest = out / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False, encoding="utf-8")
    cfg = Config.from_yaml(CONFIG)
    cfg.device = str(DEVICE).lower()
    cfg.analysis = str(ANALYSIS).lower()
    if cfg.analysis not in ("full", "tunnels", "joint_tunnels"):
        sys.exit(f'ANALYSIS = "{ANALYSIS}": use "full", "joint_tunnels" or "tunnels"')
    tunnels_only = cfg.analysis == "tunnels"
    if cfg.analysis != "full" and cfg.tunnel_region_length is None:
        sys.exit(f'ANALYSIS = "{ANALYSIS}" needs tunnel_region_length in {CONFIG} (see the comments in configs/murine_knee.yaml)')
    if cfg.device not in ("gpu", "auto", "cpu"):
        sys.exit(f"DEVICE = {DEVICE!r}: use \"gpu\", \"auto\" or \"cpu\"")
    if SCRATCH:
        Path(SCRATCH).mkdir(parents=True, exist_ok=True)
        cfg.scratch_dir = str(SCRATCH)
    levels = list(CONDITIONS)
    if REFERENCE not in levels:
        sys.exit(f"REFERENCE '{REFERENCE}' is not one of the conditions {levels}")
    versus = [c for c in levels if c != REFERENCE]

    # ---- everything that is not a progress bar goes to the log file
    console = sys.stderr
    log_path = out / "run_analysis.log"
    log_stream = open(log_path, "a", encoding="utf-8", buffering=1)
    handler = logging.StreamHandler(log_stream)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    lg = logging.getLogger("bonecanalnet")
    for h in list(lg.handlers):
        lg.removeHandler(h)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    lg.addHandler(handler)
    logging.captureWarnings(True)
    warnings.simplefilter("default")
    for noisy in ("porespy", "numba", "matplotlib", "pyvista"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    def say(text):
        tqdm.write(text, file=console)
        lg.info(text)

    lg.info("=" * 70)
    counts = ", ".join(f"{c}: {sum(r['condition'] == c for r in rows)}" for c in levels)
    say(f"BoneCanalNet {__version__} - {len(rows)} scans ({counts})  ->  {out}")
    tqdm.write(f"log: {log_path}", file=console)

    # ---- GPUs and number of parallel scans
    gpus = pick_gpus(cfg.device, say)
    if not gpus and cfg.device == "auto":
        cfg.device = "cpu"
    if str(JOBS).lower() == "auto":
        jobs = max(len(gpus), 1)
    else:
        jobs = max(int(JOBS), 1)
    jobs = min(jobs, len(rows))
    try:                                                   # is there memory for that many scans at a time?
        import psutil
        biggest = sorted((Path(r["volume"]).stat().st_size for r in rows), reverse=True)[:jobs]
        need, have = 8 * sum(biggest) / 2**30, psutil.virtual_memory().total / 2**30
        if need > 0.9 * have and jobs > 1:
            say(f"note: {jobs} scans at a time may need about {need:.0f} GB of memory; this machine has {have:.0f} GB - lower JOBS if it gets slow")
    except Exception:
        pass
    where = "CPU" if not gpus else ("GPU " + ", ".join(g["id"] for g in gpus))
    say(f"device: {where} | {jobs} scan{'s' if jobs > 1 else ''} at a time, each in a process of its own")

    bars = {}
    labels = {"noise": "1/3 noise level of the scans", "specimens": "2/3 analysing the scans    ", "statistics": "3/3 conditions + comparison",
              "tunnels": "    joint tunnels          "}

    def progress(stage, done, total, label=""):
        if stage not in bars:
            for b in bars.values():
                b.close()
            bars[stage] = tqdm(total=total, desc=labels[stage], file=console, unit="scan" if stage != "statistics" else "step",
                               ncols=118, smoothing=0, bar_format="{desc}: {percentage:3.0f}%|{bar:12}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}")
        b = bars[stage]
        b.total = total
        b.n = done
        if stage == "specimens" and label:                 # "name (GPU 0): femur: skeleton | name2 (GPU 1): ..."
            items = str(label).split(" | ")
            room = max(54 // len(items) - 3, 10)
            parts = []
            for item in items:
                name, _, step = item.partition(": ")
                m = re.match(r"(.+?) \(GPU (\S+)\)$", name)
                name = m.group(1) if m else name
                if len(items) == 1:                        # one scan at a time: its name and the current step
                    parts.append(f"{short(name, 22)} | {step}"[:54] if step else short(name, 30))
                else:                                      # several: the GPU (or the end of the name) and the step
                    tag = f"G{m.group(2)}" if m else short(name, 8)
                    parts.append(f"{tag} {step or 'done'}"[:room])
            b.set_postfix_str(" | ".join(parts), refresh=False)
        elif label:
            b.set_postfix_str(str(label)[-40:], refresh=False)
        b.refresh()

    t0 = time.time()
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = log_stream                 # prints and tracebacks of libraries go to the log
    result, error = None, None
    try:
        result = run_study(manifest, out, cfg, group="condition", ref=REFERENCE, other=versus[0] if len(versus) == 1 else None,
                           jobs=jobs, margin_pct=float(EQUIVALENCE_MARGIN), progress=progress, quiet=True,
                           gpus=[g["id"] for g in gpus] if gpus else None)
    except Exception as e:                               # noqa: BLE001 - reported below and in the log
        error = e
        lg.exception("the study stopped: %s", e)
    finally:
        sys.stdout, sys.stderr = stdout, stderr
        for b in bars.values():
            b.close()

    # ---- short summary on the console
    done = out / "manifest_analysed.csv"
    m = None
    if done.exists():
        m = pd.read_csv(done)
        ok = m[m.status == "ok"]
        print(f"\n{len(ok)} of {len(m)} scans analysed in {(time.time() - t0) / 60:.0f} min")
        for r in m[m.status != "ok"].itertuples():
            print(f"  FAILED  {r.specimen}: {str(r.message)[:150]}   (details: {Path(r.output_dir) / 'FAILED.txt'})")
    if error is not None:
        print(f"\nThe study stopped: {error}\nSee {log_path}")
        sys.exit(1)
    if cfg.device != "cpu":                               # where was every scan computed?
        print("\nGPU use (share of the distance and thickness computations done on the GPU)")
        problems = False
        for d in result.get("devices", []):
            share = d.get("gpu_share")
            if d.get("gpu_disabled"):
                text, problems = f"GPU session lost ({d['gpu_disabled'][:60]}) - finished on the CPU", True
            elif share is None or not str(d.get("device", "")).startswith("cuda"):
                text, problems = "CPU", True
            else:
                text = f"{100 * float(share):.0f} % on {d['device']}"
                problems |= float(share) < 0.8
            print(f"  {d['specimen']}: {text}")
            lg.info("GPU use %s: %s", d["specimen"], text)
        if problems:
            print("  -> not everything ran on the GPU; the reasons are in each specimen's run.log (search for \"GPU\").\n"
                  "     The results are valid either way. `bonecanalnet gpu-check` tests the GPUs of this machine.")
    # ---- were the bones identified, and did any scan raise a warning?
    import json
    unsure, warned = [], []
    for r in m[m.status == "ok"].itertuples():
        try:
            meta = json.loads((Path(r.output_dir) / "run.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        how = str((meta.get("bones") or {}).get("naming", ""))
        if how in ("unverified", "landmarks disagree") or "contradicted" in how:
            unsure.append(f"{r.specimen} ({how})")
        if meta.get("warnings"):
            warned.append(str(r.specimen))
    print(f"\nBone names: {len(m[m.status == 'ok']) - len(unsure)} of {len(m[m.status == 'ok'])} scans identified by their landmarks"
          + ("" if not unsure else "\n  check the figure \"Bones found in the scan\" in the report of: " + ", ".join(unsure)))
    if warned:
        print(f"Warnings in {len(warned)} scan(s) (listed at the top of their reports): " + ", ".join(warned[:8]) + (" ..." if len(warned) > 8 else ""))
    if cfg.analysis == "joint_tunnels":
        print("\nThis analysis was run on the JOINT TUNNELS ONLY (ANALYSIS = \"joint_tunnels\"): every descriptor of pores and network in the\n"
              "reports below describes the tunnel entries at the joint, not the pore system of the whole bones.")
    print("\nReports" if not tunnels_only else "\nOnly the joint tunnels were analysed (ANALYSIS = \"tunnels\"): no reports of the whole pore network.")
    for lv in result["describe"]:
        folder = "condition_" + "".join(c if c.isalnum() else "_" for c in str(lv))
        print(f"  condition {lv}:  {out / folder / 'condition_report.html'}")
    if "compare" in result:
        print(f"  comparison:     {out / 'comparison' / 'comparison_report.html'}")
        print(f"  3D map:         {out / 'comparison' / 'difference_map_3d.html'}")
    elif not tunnels_only:
        print("  no comparison: " + result.get("compare_error", "it needs exactly two conditions"))
    if not tunnels_only:
        print(f"  each specimen:  {out / 'specimens' / '<name>' / 'report.html'}")
    # ---- additional analysis: the tunnels that enter the bones at the joint
    if JOINT_TUNNELS or tunnels_only:
        from bonecanalnet import tunnels as TU
        over = TU.overrides_from(cfg)
        if "region_length" not in over:
            print("\nJoint tunnels: skipped. Set tunnel_region_length in " + str(CONFIG) + " (see the comments there), or JOINT_TUNNELS = False.")
        else:
            sys.stdout = sys.stderr = log_stream
            tun, tun_error = None, None
            try:
                tun = TU.run_study(out, group="condition", ref=REFERENCE, other=versus[0] if len(versus) == 1 else None,
                                   margin_pct=float(EQUIVALENCE_MARGIN), progress=progress, **over)
            except Exception as e:                           # noqa: BLE001 - the main analysis is finished; report and go on
                tun_error = e
                lg.exception("joint tunnels stopped: %s", e)
            finally:
                sys.stdout, sys.stderr = stdout, stderr
                for b in bars.values():
                    b.close()
            if tun_error is not None:
                print(f"\nJoint tunnels stopped: {tun_error}\nSee {log_path}")
            else:
                s_all = tun["summary"][tun["summary"].bone == "all"]
                print("\nJoint tunnels (channels that enter the bones through their surface at the joint)")
                for c in levels:
                    d = s_all[s_all["condition"].astype(str) == c]
                    if len(d):
                        print(f"  {c}: {d.n_tunnels.mean():.1f} per scan (range {int(d.n_tunnels.min())} to {int(d.n_tunnels.max())}), "
                              f"{d.n_windows.mean():.1f} windows and {d.n_blind_tunnels.mean():.1f} blind tunnels per scan")
                for c in tun.get("checks", []):
                    print("  note: " + c)
                for lv, f in (tun.get("condition_reports") or {}).items():
                    print(f"  condition {lv}:  {f}")
                print(f"  comparison:     {out / 'joint_tunnels' / 'tunnel_comparison.html'}")
                if tun.get("map_3d"):
                    print(f"  3D map:         {tun['map_3d']}")
                print(f"  each specimen:  {out / 'specimens' / '<name>' / 'joint_tunnels' / 'tunnel_report.html'}  (3D: tunnels_3d.html, labels: tunnel_labels.tif)")
    print(f"Log: {log_path}")


if __name__ == "__main__":
    main()
