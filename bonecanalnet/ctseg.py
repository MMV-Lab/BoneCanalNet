"""Bone segmentation of a raw (grey-value) CT reconstruction.

The analysis needs a binary bone mask.  When the input is a grey-value CT
volume, this module derives the mask, with one threshold per scan that is
computed from the data:

1. *Scanned region.*  Reconstructions are often padded with a constant value
   outside the reconstructed cylinder or after re-orientation.  Padding is
   found as blocks of identical voxels connected to the volume border and is
   excluded from the histogram; later it is treated as a wall, so that bones
   cut by the edge of the scan are closed there.
2. *Noise reduction.*  A small Gaussian filter (Bouxsein et al. 2010).
3. *Threshold.*  Air usually dominates the histogram of a CT scan, so a
   global Otsu threshold tends to separate air from everything else.  The
   threshold is therefore computed from the grey values *in the neighbourhood
   of dense material only* (blocks that contain bone), where the histogram
   holds two classes: bone and what surrounds it (marrow, soft tissue, air in
   the pores).  Otsu's criterion (default) or the midpoint between the two
   modes ("ISO-50") gives the threshold.
4. *Objects that are not bone.*  Large objects whose densest parts stay far
   below the bone peak (sample holder, tube) are reported and removed in
   ``segment.find_bones``.

Everything runs slab by slab; the grey volume is never held in memory.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

log = logging.getLogger("bonecanalnet")

K_VALID = 4          # block size (voxels) of the coarse scanned-region and grey maps


# ------------------------------------------------------------------------- input
def read_xtekct(path) -> dict:
    """Parse a Nikon ``.xtekct`` parameter file (``key=value`` lines)."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line and not line.lstrip().startswith("["):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def scan_metadata(path) -> dict:
    """Voxel size and shape from a sidecar file next to the volume, if there is
    one (``.xtekct``).  Returns ``{}`` when nothing is found."""
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    cands = sorted(folder.glob(path.stem + "*.xtekct")) or sorted(folder.glob("*.xtekct"))
    if not cands:
        return {}
    d = read_xtekct(cands[0])
    try:
        meta = {"sidecar": cands[0].name,
                "shape_zyx": (int(d["VoxelsZ"]), int(d["VoxelsY"]), int(d["VoxelsX"])),
                "voxel_size": float(d["VoxelSizeX"]), "unit": d.get("Units", "mm")}
        if abs(float(d["VoxelSizeY"]) - meta["voxel_size"]) > 1e-6 * meta["voxel_size"] or \
                abs(float(d["VoxelSizeZ"]) - meta["voxel_size"]) > 1e-6 * meta["voxel_size"]:
            log.warning("%s: voxels are not isotropic - the analysis assumes isotropic voxels", cands[0].name)
        return meta
    except (KeyError, ValueError):
        return {}


def load_grey(path, cfg=None):
    """Open a grey-value volume without reading it: TIFF (memory-mapped when
    uncompressed), folder of TIFF slices, ``.npy``, or headerless raw data
    (``.raw``, ``.vol``) whose shape comes from ``raw_shape`` or a sidecar."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf in (".raw", ".vol"):
        shape = getattr(cfg, "raw_shape", None) or scan_metadata(path).get("shape_zyx")
        if not shape:
            raise ValueError(f"{path.name}: raw volume - give `raw_shape: [z, y, x]` (and `raw_dtype`) or put the .xtekct file next to it")
        dtype = np.dtype(getattr(cfg, "raw_dtype", None) or "float32")
        skip = int(getattr(cfg, "raw_header_bytes", 0) or 0)
        need = int(np.prod(shape)) * dtype.itemsize + skip
        if path.stat().st_size < need:
            raise ValueError(f"{path.name}: file has {path.stat().st_size} bytes, but shape {tuple(shape)} x {dtype} needs {need}")
        return np.memmap(path, dtype=dtype, mode="r", offset=skip, shape=tuple(int(s) for s in shape))
    from .io import load_volume
    return load_volume(path, None)


def looks_binary(vol) -> bool:
    """True if the volume holds at most two distinct values (a segmentation)."""
    st = [max(1, s // 48) for s in vol.shape]
    sample = np.asarray(vol[::st[0], ::st[1], ::st[2]]).ravel()
    return sample.dtype == bool or len(np.unique(sample)) <= 2


# ------------------------------------------------------- slices that do not belong to the scan
def _reduced_slice(vol, z, step, block):
    """Slice ``z`` on a coarse grid: every ``step``-th pixel, then block means."""
    a = np.asarray(vol[z, ::step, ::step], dtype=np.float32)
    s = [d // block * block for d in a.shape]
    return a[:s[0], :s[1]].reshape(s[0] // block, block, s[1] // block, block).mean(axis=(1, 3))


def find_artifact_slices(vol, max_run=6, factor=8.0):
    """Slices of a stack that do not belong to the volume.

    When a slice of a scan cannot be read, stacking programs put a
    placeholder in its place (a blank image, an error text, another picture).
    In the volume this is a plane that has nothing to do with the slices
    around it; thresholded, it becomes a sheet of "bone" across the scan.

    In a real volume neighbouring slices are nearly the same.  Each slice is
    reduced to a coarse image, and the mean absolute difference to the slice
    before it is compared with the usual value around that position (median
    over 51 slices).  A run of up to ``max_run`` slices is foreign if

    * the change into the run and the change out of it are both more than
      ``factor`` times the usual change, and
    * the slices just before and just after the run agree with each other
      (their difference is less than half of either jump): the volume
      continues behind the run as if it were not there.

    The second condition keeps real abrupt changes - the flat cut of a sawn
    bone, the edge of a holder - which are a single jump.  At the two ends of
    the stack one or two slices are tested against the next slices only.
    Works for grey-value volumes and for segmentations.  Returns a list of
    ``(first, last, strength)``; strength = jump / usual change."""
    nz = int(vol.shape[0])
    if vol.ndim != 3 or nz < 12:
        return []
    step = int(max(1, np.ceil(max(vol.shape[1:]) / 640)))
    block = 4 if min(vol.shape[1:]) // step >= 32 else 1
    M = int(max(1, max_run)) + 1
    D = np.full((nz, M + 1), np.nan, np.float64)          # D[z, k] = difference between slice z and slice z - k
    ring = []
    for z in range(nz):
        r = _reduced_slice(vol, z, step, block)
        for k, q in enumerate(reversed(ring), start=1):
            D[z, k] = float(np.abs(r - q).mean())
        ring.append(r)
        if len(ring) > M:
            ring.pop(0)
    d1 = D[:, 1].copy()
    d1[0] = np.nanmedian(d1[1:])
    base = ndi.median_filter(d1, size=51, mode="reflect")
    floor = 1e-6 * max(float(np.nanmax(d1)), 1e-12)
    jump = d1 > np.maximum(factor * base, floor)
    jump[0] = False
    out = []
    z = 1
    while z < nz:
        if not jump[z]:
            z += 1
            continue
        found = None
        for L in range(1, M):                               # run z .. z+L-1, behind it slice z+L
            e = z + L
            if e >= nz:
                break
            if jump[e] and D[e, L + 1] < 0.5 * min(d1[z], d1[e]):
                found = (z, e - 1, float(min(d1[z], d1[e]) / max(base[z], floor)))
                break
        if found:
            out.append(found)
            z = found[1] + 2
        else:
            z += 1
    # ---- the ends of the stack: one or two slices that differ from all that follows
    taken = {i for a, b, _ in out for i in range(a - 1, b + 2)}
    for L in (1, 2):
        if jump[L] and not any(jump[L + 1:L + 4]) and L not in taken and not any(a == 0 for a, _, _ in out):
            out.append((0, L - 1, float(d1[L] / max(base[min(L + 3, nz - 1)], floor))))
        e = nz - L                                          # run e .. nz-1
        if jump[e] and not any(jump[max(e - 3, 1):e]) and e not in taken and not any(b == nz - 1 for _, b, _ in out):
            out.append((e, nz - 1, float(d1[e] / max(base[max(e - 4, 0)], floor))))
    return sorted(out)


def _writable(vol):
    """The volume in a form whose slices can be replaced without touching the
    file: a copy-on-write map for memory-mapped files (only the replaced
    slices take memory), the array itself if it is in memory."""
    if isinstance(vol, np.memmap) and getattr(vol, "filename", None):
        return np.memmap(vol.filename, dtype=vol.dtype, mode="c", offset=vol.offset, shape=vol.shape)
    if isinstance(vol, np.ndarray) and vol.flags.writeable:
        return vol
    return np.array(vol)


def repair_slices(vol, cfg=None):
    """Find the slices that do not belong to the scan (:func:`find_artifact_slices`)
    and replace them from their neighbours: grey values by linear
    interpolation between the slices before and after the run, a segmentation
    by the nearer of the two.  The file is not changed.  Returns the volume
    and a list of ``{"first", "last", "strength"}``."""
    mode = getattr(cfg, "repair_slices", "auto")
    if mode in (False, None) or str(mode).lower() in ("false", "off", "no", "none"):
        return vol, []
    runs = find_artifact_slices(vol, int(getattr(cfg, "repair_max_run", 6) or 6))
    if not runs:
        return vol, []
    binary = looks_binary(vol)
    w = _writable(vol)
    nz = w.shape[0]
    for a, b, strength in runs:
        lo, hi = a - 1, b + 1
        for z in range(a, b + 1):
            if lo < 0:
                w[z] = w[hi]
            elif hi >= nz:
                w[z] = w[lo]
            elif binary:
                w[z] = w[lo] if (z - lo) <= (hi - z) else w[hi]
            else:
                t = (z - lo) / float(hi - lo)
                w[z] = ((1 - t) * np.asarray(w[lo], np.float32) + t * np.asarray(w[hi], np.float32)).astype(w.dtype)
        log.warning("slice%s %s of the stack do%s not belong to the scan (%.0f times the usual change between neighbouring slices, "
                    "and the volume continues behind): replaced from the neighbouring slices. Such a slice is usually a "
                    "placeholder written when an image of the stack could not be read - check the original files.",
                    "s" if b > a else "", f"{a}-{b}" if b > a else str(a), "" if b > a else "es", strength)
    return w, [{"first": int(a), "last": int(b), "strength": round(float(s_), 1)} for a, b, s_ in runs]


# ------------------------------------------------------------------ scanned region
def _pad_value(vol):
    """Constant value of the padding, or None.  Padding is assumed when the
    eight corner blocks of the volume are constant and equal."""
    n = [min(6, s) for s in vol.shape]
    vals = []
    for z in (slice(0, n[0]), slice(-n[0], None)):
        for y in (slice(0, n[1]), slice(-n[1], None)):
            for x in (slice(0, n[2]), slice(-n[2], None)):
                blk = np.asarray(vol[z, y, x])
                vals.append((blk.min(), blk.max()))
    const = [a for a, b in vals if a == b]
    if len(const) >= 4 and len(set(const)) == 1:       # at least half of the corners, all the same value
        return const[0]
    return None


def _clean_wall(wall, pad=None):
    """Make sure that the "wall" is the outside of the scanned region and
    nothing else.

    The padding around the scanned region (outside the reconstruction
    cylinder, or around a re-oriented volume) is recognised by its constant
    value.  If the reconstruction clips air to the same value, blocks of air
    inside the scanned region are constant too, the wall floods the air, and
    whatever lies between a bone and that "wall" - soft tissue, the surroundings
    of a speck of debris - is enclosed and would be counted as pore space.

    A real scanned region is convex in every slice (a disc, a rectangle).  Each
    slice of the scanned region is therefore compared with its convex hull:

    * if the region fills its hulls (at least 90 %), the wall becomes the
      outside of the hulls - a clean, convex boundary;
    * otherwise the constant value is not confined to the padding: the edge of
      the scanned region cannot be told from air, and no wall is used.  Bones
      cut by the scan are then closed by the lids on the faces of the volume
      and by filling their cross-sections.

    Returns the cleaned wall (coarse, boolean) and a record for ``run.json``."""
    from skimage.morphology import convex_hull_image
    scanned = ~wall
    hull = np.zeros_like(scanned)
    for z in range(scanned.shape[0]):
        if scanned[z].any():
            hull[z] = convex_hull_image(scanned[z])
    n_s, n_h = int(scanned.sum()), int(hull.sum())
    solidity = n_s / max(n_h, 1)
    rec = {"padding_value": None if pad is None else float(pad), "padding_fraction": float(wall.mean()), "convexity": round(float(solidity), 3)}
    if solidity >= 0.9:
        rec["wall"] = "used"
        return ~hull, rec
    rec["wall"] = "not used: the padding value also fills air inside the scanned region"
    log.info("the padding value (%s) also fills the air of the scan (the constant region is not the outside of a convex scanned "
             "region: convexity %.2f) - the edge of the scanned region is not used as a wall", pad, solidity)
    return np.zeros_like(wall), rec


def _block_all(a, k):
    s = [d // k * k for d in a.shape]
    v = a[:s[0], :s[1], :s[2]].reshape(s[0] // k, k, s[1] // k, k, s[2] // k, k)
    return v.all(axis=(1, 3, 5))


def _block_reduce(a, k, fn):
    s = [d // k * k for d in a.shape]
    v = a[:s[0], :s[1], :s[2]].reshape(s[0] // k, k, s[1] // k, k, s[2] // k, k)
    return fn(v, axis=(1, 3, 5))


def _slabs(n, thick):
    return [(a, min(a + thick, n)) for a in range(0, n, thick)]


def _smooth_slab(vol, a, b, sigma, margin=0):
    """Gaussian-filtered float32 copy of slices a..b (halo handled).  With
    ``margin`` the result also holds up to that many extra slices on each side;
    returns ``(block, first_slice_of_a_in_block)`` in that case."""
    h = int(np.ceil(4 * sigma)) if sigma > 0 else 0
    a2, b2 = max(a - margin, 0), min(b + margin, vol.shape[0])
    lo, hi = max(a2 - h, 0), min(b2 + h, vol.shape[0])
    blk = np.asarray(vol[lo:hi], dtype=np.float32)
    if sigma > 0:
        blk = ndi.gaussian_filter(blk, sigma, mode="nearest", truncate=4.0)
    blk = blk[a2 - lo:a2 - lo + (b2 - a2)]
    return (blk, a - a2) if margin else blk


def classify_slab(vol, a, b, info):
    """Bone mask of slices a..b for the threshold record ``info``.

    ``adaptive``: the threshold of a voxel is the midpoint between the bone
    level and the *local* background (the minimum within about ``adaptive_reach``
    voxels), kept between the midpoints for the lowest and for the highest
    class below bone.  Bone/air and bone/marrow interfaces are then both cut at
    half height.  The neighbourhood is small on purpose: it must reach the
    material that touches the bone, not a third material behind a thin layer."""
    sign = np.float32(1.0 if info["bone_is_bright"] else -1.0)
    if info["method"] == "adaptive" and info["threshold_low"] != info["threshold_high"]:
        reach = int(max(1, info.get("adaptive_reach", 2)))
        blk, o = _smooth_slab(vol, a, b, info["denoise_sigma_vox"], margin=reach)
        blk = blk * sign
        t = ndi.minimum_filter(blk, size=3, mode="nearest")           # cube of 3, then crosses: a rounded neighbourhood
        for _ in range(reach - 1):
            t = np.minimum(np.minimum(ndi.minimum_filter1d(t, 3, axis=0, mode="nearest"),
                                      ndi.minimum_filter1d(t, 3, axis=1, mode="nearest")),
                           ndi.minimum_filter1d(t, 3, axis=2, mode="nearest"))
        t += np.float32(sign * info["mode_bone"])
        t *= np.float32(0.5)
        lo, hi = sorted((sign * info["threshold_low"], sign * info["threshold_high"]))
        np.clip(t, lo, hi, out=t)
        m = blk > t
        return m[o:o + (b - a)], blk[o:o + (b - a)]
    blk = _smooth_slab(vol, a, b, info["denoise_sigma_vox"]) * sign
    return blk > np.float32(sign * info["threshold"]), blk


# ----------------------------------------------------------------------- threshold
def otsu(hist, centers):
    """Otsu threshold of a histogram; also returns eta = between-class variance
    / total variance (1 = two perfectly separated classes)."""
    h = hist.astype(np.float64)
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m = np.cumsum(h * centers)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu0 = m / w0; mu1 = (m[-1] - m) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2
    between[~np.isfinite(between)] = 0
    k = int(np.argmax(between))
    mu = m[-1] / w0[-1]
    total = float((h * (centers - mu) ** 2).sum())
    eta = float(between[k] / w0[-1] / total) if total > 0 else 0.0
    return float(0.5 * (centers[k] + centers[min(k + 1, len(centers) - 1)])), eta, float(mu0[k]), float(mu1[k])


def _mode(hist, centers, mask):
    """Location of the highest peak of a lightly smoothed histogram inside ``mask``."""
    if not mask.any():
        return float("nan")
    h = ndi.gaussian_filter1d(hist.astype(float), 3.0)
    h = np.where(mask, h, -1)
    return float(centers[int(np.argmax(h))])


def noise_sd(vol, pad=None, n_blocks=16, size=48):
    """Standard deviation of the image noise, from the high-pass residual of a
    few blocks.  The median absolute deviation ignores isolated edges; blocks
    full of fine bone structure still give too high a value, so the lower
    quartile of the blocks is taken."""
    rng = np.random.default_rng(0)
    res = []
    for _ in range(n_blocks):
        o = [int(rng.integers(0, max(1, s - size))) for s in vol.shape]
        blk = np.asarray(vol[o[0]:o[0] + size, o[1]:o[1] + size, o[2]:o[2] + size], dtype=np.float32)
        if pad is not None and (blk == pad).mean() > 0.2:
            continue
        r = (blk - ndi.gaussian_filter(blk, 1.0, mode="nearest"))[4:-4, 4:-4, 4:-4]
        res.append(1.4826 * np.median(np.abs(r - np.median(r))) / 0.946)
    return float(np.percentile(res, 25)) if res else 0.0


def _noise_factor(sigma):
    """Factor by which a 3D Gaussian filter reduces the SD of white noise."""
    if sigma <= 0:
        return 1.0
    x = np.arange(-int(np.ceil(4 * sigma)), int(np.ceil(4 * sigma)) + 1)
    g = np.exp(-0.5 * (x / sigma) ** 2); g /= g.sum()
    return float((g ** 2).sum() ** 1.5)


def auto_threshold(vol, cfg, valid_fn=None):
    """Bone threshold of one scan.  Returns a dict with the threshold (grey
    value), the method, the modes of bone and of its surroundings, a
    separability index and the histograms (for the QC figure).

    ``denoise_sigma: auto`` picks the weakest noise filter (0.5 to 1.2 voxels)
    that puts the threshold at least five noise standard deviations away from
    bone and from the material next to it: strong enough to avoid speckle,
    no stronger, because every filter also removes fine structure."""
    ds = getattr(cfg, "denoise_sigma", "auto")
    if isinstance(ds, str):
        from dataclasses import replace
        first = auto_threshold(vol, replace(cfg, denoise_sigma=0.8))
        sn = noise_sd(vol, first["padding_value"])
        half = 0.5 * abs(first["mode_bone"] - first["mode_adjacent"])
        grid = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
        pick = next((g for g in grid if sn * _noise_factor(g) <= half / 5.0), grid[-1])
        out = first if abs(pick - 0.8) < 1e-9 else auto_threshold(vol, replace(cfg, denoise_sigma=pick))
        out.update(noise_sd=sn, contrast_to_noise=float(2 * half / sn) if sn > 0 else float("inf"), denoise="auto")
        return out
    sigma = float(ds)
    sign = 1.0 if getattr(cfg, "bone_is_bright", True) else -1.0
    nz = vol.shape[0]
    st = [max(1, s // 160) for s in vol.shape]
    sample = np.asarray(vol[::st[0], ::st[1], ::st[2]], dtype=np.float32) * sign
    pad = _pad_value(vol)
    sv = sample[sample != (pad * sign)] if pad is not None else sample.ravel()
    if sv.size < 1000:
        raise ValueError("the volume holds almost no data outside the padding value")
    lo, hi = np.percentile(sv, [0.05, 99.95])
    span = max(hi - lo, 1e-6)
    lo, hi = lo - 0.05 * span, hi + 0.15 * span
    nb, nbm = 1024, 64
    edges = np.linspace(lo, hi, nb + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    H2 = np.zeros((nb, nbm), np.float64)
    thick = 48
    slabs = _slabs(nz, thick)
    step = max(1, int(round(len(slabs) / max(1, min(len(slabs), 12)))))       # about a dozen slabs spread over the scan
    kb = 8
    for a, b in slabs[::step]:
        blk = _smooth_slab(vol, a, b, sigma) * np.float32(sign)
        s = [d // kb * kb for d in blk.shape]
        blk = blk[:s[0], :s[1], :s[2]]
        if blk.size == 0:
            continue
        if pad is not None:
            raw = np.asarray(vol[a:a + s[0], :s[1], :s[2]])
            ok = raw != pad
        else:
            ok = None
        bmax = _block_reduce(blk, kb, np.max)
        bmax = ndi.maximum_filter(bmax, size=3)                       # one block of margin around dense material
        bmax = np.repeat(np.repeat(np.repeat(bmax, kb, 0), kb, 1), kb, 2)
        vi = np.clip(((blk - lo) / (hi - lo) * nb).astype(np.int32), 0, nb - 1)
        bi = np.clip(((bmax - lo) / (hi - lo) * nbm).astype(np.int32), 0, nbm - 1)
        flat = vi * nbm + bi
        if ok is not None:
            flat = flat[ok]
        H2 += np.bincount(flat.ravel(), minlength=nb * nbm).reshape(nb, nbm)
    h_all = H2.sum(1)
    if h_all.sum() < 1000:
        raise ValueError("no valid voxels found for the histogram")
    # seed level: "certainly dense" = upper threshold of a three-class split of the whole histogram
    from skimage.filters import threshold_multiotsu
    hr = h_all.reshape(256, -1).sum(1)
    cr = centers.reshape(256, -1).mean(1)
    try:
        t_seed = float(threshold_multiotsu(classes=3, hist=(hr, cr))[-1])
    except Exception:
        t_seed = otsu(h_all, centers)[0]
    t_glob, eta_glob, _, _ = otsu(h_all, centers)
    t_seed = max(t_seed, t_glob)
    bm_centers = lo + (np.arange(nbm) + 0.5) / nbm * (hi - lo)
    near = bm_centers >= t_seed
    h_near = H2[:, near].sum(1)
    if h_near.sum() < 0.0005 * h_all.sum():           # hardly any dense material: fall back to the whole histogram
        h_near = h_all
    # Grey-value classes near bone = prominent peaks of the histogram.  Bone is the class with the
    # highest grey value, however small its peak is next to air.  Bone can border two materials
    # (marrow or soft tissue in the pores, air outside); the pore analysis depends on the
    # bone / pore-content interface, so the threshold is placed between bone and the class
    # *next to it on the grey scale*.
    from scipy.signal import find_peaks
    hs = ndi.gaussian_filter1d(h_near.astype(float), 4.0)
    pk, pr = find_peaks(np.r_[0, hs, 0], height=0.002 * hs.max(), prominence=0.0005 * hs.max(), distance=max(nb // 40, 1))
    pk = pk - 1
    good = pr["prominences"] >= 0.35 * hs[pk]                       # a real peak, not a ripple on a slope
    pk = pk[good]
    if len(pk) >= 2:                                                # each class must also hold a share of the voxels
        cuts = [0] + [int(pk[i] + np.argmin(hs[pk[i]:pk[i + 1] + 1])) for i in range(len(pk) - 1)] + [nb]
        mass = np.array([h_near[cuts[i]:cuts[i + 1]].sum() for i in range(len(pk))]) / h_near.sum()
        keep = mass >= 0.005
        keep[-1] = keep[-1] or mass[-1] >= 0.001                    # bone may be a small share of its neighbourhood
        pk = pk[keep]
    lo_cut = 0
    if len(pk) >= 2:
        mode_bone = float(centers[pk[-1]])
        peaks_gv = [float(centers[i]) for i in pk[:-1]]
        mode_adj = peaks_gv[-1]
        mode_bg = float(centers[pk[int(np.argmax(hs[pk[:-1]]))]])
        if len(pk) >= 3:                                            # several classes below bone: cut at the valley before the last one
            lo_cut = int(pk[-3] + np.argmin(hs[pk[-3]:pk[-2] + 1]))
    else:                                                           # no clear peaks: split the histogram by Otsu's criterion
        t_first, _, _, _ = otsu(h_near, centers)
        mode_bone = _mode(h_near, centers, centers > t_first)
        mode_adj = mode_bg = _mode(h_near, centers, centers < t_first)
        peaks_gv = [mode_adj]
        log.warning("the grey-value histogram near bone has no clear peaks for bone and its surroundings - "
                    "threshold from Otsu's criterion; check the segmentation figure")
    sel = np.arange(nb) >= lo_cut
    t_otsu, eta, mu_bg, mu_bone = otsu(np.where(sel, h_near, 0), centers)
    method = str(getattr(cfg, "threshold_method", "midpoint")).lower()
    user = getattr(cfg, "threshold", "auto")
    mode_low = peaks_gv[0] if peaks_gv else mode_adj
    t_high, t_low = 0.5 * (mode_bone + mode_adj), 0.5 * (mode_bone + mode_low)
    if not isinstance(user, str):
        thr, method = float(user) * sign, "fixed"
    elif method == "otsu":
        thr = t_otsu
    elif method == "adaptive":
        thr = t_high                             # `threshold` is then the value used at bone / pore-content interfaces
    else:
        thr, method = t_high, "midpoint"
    frac = float(h_all[centers > thr].sum() / h_all.sum())
    info = {"threshold": float(thr * sign), "method": method, "threshold_otsu": float(t_otsu * sign),
            "threshold_midpoint": float(0.5 * (mode_bone + mode_adj) * sign), "threshold_global_otsu": float(t_glob * sign),
            "mode_bone": float(mode_bone * sign), "mode_adjacent": float(mode_adj * sign), "mode_surroundings": float(mode_bg * sign),
            "classes_below_bone": [p_ * sign for p_ in peaks_gv],
            "threshold_high": float(t_high * sign), "threshold_low": float(t_low * sign),
            "adaptive_reach": int(getattr(cfg, "adaptive_reach", 2)),
            "mean_bone": float(mu_bone * sign), "mean_adjacent": float(mu_bg * sign),
            "separability": float(eta), "bone_fraction_of_scan": frac, "padding_value": None if pad is None else float(pad),
            "denoise_sigma_vox": sigma, "bone_is_bright": bool(sign > 0),
            # position of the threshold between the class next to bone and bone: comparable between scans with different grey scaling
            "threshold_relative": float((thr - mode_adj) / (mode_bone - mode_adj)) if mode_bone != mode_adj else float("nan"),
            "_hist": {"centers": (centers * sign).tolist(), "all": h_all.tolist(), "near_bone": h_near.tolist()}}
    if eta < 0.6:
        log.warning("bone and its surroundings are poorly separated in the grey-value histogram (separability %.2f). "
                    "Check the segmentation figure; consider a fixed `threshold`.", eta)
    if not (0.0005 < frac < 0.6):
        log.warning("the automatic threshold marks %.1f %% of the scan as bone - check the segmentation figure", 100 * frac)
    return info


# -------------------------------------------------------------------- segmentation
def segment(vol, cfg, out_dir, scratch_dir=None):
    """Segment bone in a grey-value volume.

    Returns ``(mask, aux, info)``: ``mask`` is a uint8 memory-mapped volume
    (1 = bone), ``aux`` holds coarse maps (stride ``K_VALID``): ``wall`` (True
    outside the scanned region) and ``grey`` (block means of the filtered grey
    values), and ``info`` the threshold record of :func:`auto_threshold`."""
    out_dir = Path(out_dir)
    info = auto_threshold(vol, cfg)
    pad = info["padding_value"]
    scratch = Path(scratch_dir or out_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    mpath = scratch / "bone_mask_work.tif"
    mask = tifffile.memmap(str(mpath), shape=tuple(vol.shape), dtype=np.uint8, bigtiff=True)
    k = K_VALID
    cs = [int(np.ceil(s / k)) for s in vol.shape]
    wall = np.zeros(cs, bool)
    grey = np.zeros(cs, np.float32)
    thick = 48                                  # multiple of K_VALID
    n_bone = 0
    for a, b in _slabs(vol.shape[0], thick):
        m, blk = classify_slab(vol, a, b, info)
        if pad is not None:
            raw_pad = np.asarray(vol[a:b]) == pad
            m &= ~raw_pad
        mask[a:b] = m
        n_bone += int(m.sum())
        # coarse maps (pad the slab to a multiple of k by edge replication)
        pw = [(0, (-d) % k) for d in blk.shape]
        g = _block_reduce(np.pad(blk, pw, mode="edge"), k, np.mean)
        grey[a // k:a // k + g.shape[0]] = g
        if pad is not None:
            wall[a // k:a // k + g.shape[0]] = _block_all(np.pad(raw_pad, pw, mode="edge"), k)
    mask.flush()
    if pad is not None and wall.any():
        # padding = constant blocks connected to the border of the volume
        import cc3d
        lab = cc3d.connected_components(wall, connectivity=6)
        keep = set()
        for ax in range(3):
            for side in (0, -1):
                sl = [slice(None)] * 3; sl[ax] = side
                keep.update(np.unique(lab[tuple(sl)]).tolist())
        keep.discard(0)
        wall = np.isin(lab, list(keep)) if keep else np.zeros_like(wall)
        wall, info["scanned_region"] = _clean_wall(wall, pad)
    info["bone_voxels"] = n_bone
    info["bone_fraction_of_scan"] = n_bone / float(np.prod(vol.shape) - wall.sum() * k ** 3)
    info["scanned_fraction_of_volume"] = float(1 - wall.mean())
    aux = {"wall": wall if wall.any() else None, "grey": grey, "info": info, "stride": k, "mask_path": str(mpath)}
    log.info("bone threshold %.5g (%s; bone mode %.5g, class next to bone %.5g, separability %.2f) -> %.2f %% of the scanned region is bone",
             info["threshold"], info["method"], info["mode_bone"], info["mode_adjacent"], info["separability"],
             100 * info["bone_fraction_of_scan"])
    return mask, aux, info


def qc_figure(vol, mask, info, path, voxel_size=1.0, unit="vox"):
    """Grey-value sections with the outline of the segmented bone, and the
    histogram with the threshold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = [max(1, s // 64) for s in mask.shape]
    sub = np.asarray(mask[::st[0], ::st[1], ::st[2]]) > 0
    if sub.any():
        cen = [int(np.median(np.nonzero(sub)[i]) * st[i]) for i in range(3)]
    else:
        cen = [s // 2 for s in mask.shape]
    sigma = info["denoise_sigma_vox"]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.6), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    h = int(np.ceil(4 * sigma)) if sigma > 0 else 0
    z0 = max(cen[0] - h, 0)
    zs = ndi.gaussian_filter(np.asarray(vol[z0:cen[0] + h + 1], dtype=np.float32), sigma)[cen[0] - z0] if sigma > 0 \
        else np.asarray(vol[cen[0]], dtype=np.float32)
    secs = [(zs, np.asarray(mask[cen[0]]) > 0, f"section across axis 0 (slice {cen[0]})"),
            (np.asarray(vol[:, cen[1], :], dtype=np.float32), np.asarray(mask[:, cen[1], :]) > 0, f"section across axis 1 (slice {cen[1]})"),
            (np.asarray(vol[:, :, cen[2]], dtype=np.float32), np.asarray(mask[:, :, cen[2]]) > 0, f"section across axis 2 (slice {cen[2]})")]
    lo = info["mode_surroundings"] - 0.6 * abs(info["mode_bone"] - info["mode_surroundings"])
    hi = info["mode_bone"] + 0.4 * abs(info["mode_bone"] - info["mode_surroundings"])
    lo, hi = min(lo, hi), max(lo, hi)
    for ax, (img, m, title) in zip(axes[:3], secs):
        if img.shape[0] > img.shape[1]:
            img, m = img.T, m.T
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        if m.any() and not m.all():
            ax.contour(m, levels=[0.5], colors=["#f47230"], linewidths=0.5)
        ax.set_title(title, fontsize=10, loc="left"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    ax = axes[3]
    c = np.asarray(info["_hist"]["centers"]); ha = np.asarray(info["_hist"]["all"]); hn = np.asarray(info["_hist"]["near_bone"])
    ax.step(c, ha / ha.max(), where="mid", color="#9c9c9c", lw=1.2, label="whole scan")
    ax.step(c, hn / max(hn.max(), 1), where="mid", color="#257de0", lw=1.6, label="around dense material")
    ax.axvline(info["threshold"], color="#f47230", lw=1.8, label=f"threshold ({info['method']})")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 2)
    ax.set_xlabel("grey value (after noise filter)"); ax.set_ylabel("relative frequency (log scale)")
    ax.set_title("Grey-value histogram", fontsize=10, loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Bone segmentation: outline of the segmented bone (orange) on the CT sections", x=0.01, ha="left", fontweight="bold")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)
