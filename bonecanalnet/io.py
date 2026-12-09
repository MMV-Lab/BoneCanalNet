"""Volume input / output."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import tifffile

log = logging.getLogger("bonecanalnet")


def load_volume(path, bone_value=None) -> np.ndarray:
    """Load a 3D binary segmentation.

    Supported: (Big)TIFF stack, folder of 2D TIFF slices, ``.npy``, ``.zarr``.
    Uncompressed TIFFs are memory-mapped, so only the sub-volumes that are
    actually processed are read into RAM.  Returns a boolean-like array
    (``uint8``/``bool`` or a read-only memmap) with bone == True.
    """
    path = Path(path)
    if path.is_dir() and not path.suffix == ".zarr":
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".tif", ".tiff"))
        if not files:
            raise FileNotFoundError(f"No TIFF slices in {path}")
        vol = tifffile.imread([str(f) for f in files])
    elif path.suffix == ".npy":
        vol = np.load(path, mmap_mode="r")
    elif path.suffix == ".zarr":
        import zarr
        vol = np.asarray(zarr.open(str(path), mode="r"))
    else:
        try:
            vol = tifffile.memmap(str(path), mode="r")
            log.info("memory-mapped %s", path.name)
        except Exception:
            vol = tifffile.imread(str(path))
    if vol.ndim != 3:
        vol = np.squeeze(vol)
    if vol.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {vol.shape}")
    log.info("volume %s shape=%s dtype=%s", path.name, vol.shape, vol.dtype)
    return vol


def binarize(block: np.ndarray, bone_value=None) -> np.ndarray:
    """Boolean bone mask of a (sub-)volume."""
    if block.dtype == bool:
        return np.ascontiguousarray(block)
    return (block == bone_value) if bone_value is not None else (block != 0)


def save_tiff(path, arr, voxel_size=1.0, unit="um"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), arr, compression="zlib", bigtiff=arr.nbytes > 3.5e9,
                     metadata={"spacing": voxel_size, "unit": unit, "axes": "ZYX"},
                     resolution=(1.0 / voxel_size, 1.0 / voxel_size))
