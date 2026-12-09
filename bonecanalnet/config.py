"""Configuration.

Every *size* parameter can be given either
  * as a number  -> interpreted in physical units (same unit as ``voxel_size``), or
  * as a string ending in ``vox`` (e.g. ``"15vox"``) -> interpreted in voxels.
Defaults are expressed in voxels so the pipeline runs out-of-the-box; for a
study, set them in physical units so they are identical for all specimens.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    # ------------------------------------------------------------ input
    voxel_size: float = 1.0           # isotropic voxel edge length
    unit: str = "vox"                 # label of the physical unit (e.g. "um")
    bone_value: int | None = None     # value of bone voxels (None: any non-zero)
    downsample: int = 1               # analyse at reduced resolution (preview / very large volumes)
    # ------------------------------------------- raw CT input (grey values)
    input: str = "auto"               # "auto": two grey values = segmentation, otherwise raw CT | "segmentation" | "ct"
    threshold: Any = "auto"           # "auto": computed per scan | number: fixed grey value (e.g. one value for a whole study)
    threshold_method: str = "midpoint"  # "midpoint" (half-way between bone and the class next to it) | "adaptive" | "otsu"
    adaptive_reach: int = 2           # distance (voxels) within which the local background is taken
    denoise_sigma: Any = "auto"       # Gaussian noise filter before thresholding: "auto" (from the noise level) or voxels (0 = off)
    bone_is_bright: bool = True       # False if bone is dark in the reconstruction
    exclude_low_density_objects: bool = True   # drop large objects much less dense than bone (sample holder)
    raw_shape: Any = None             # [z, y, x] of headerless .raw / .vol data (not needed with an .xtekct file)
    raw_dtype: str = "float32"
    raw_header_bytes: int = 0
    repair_slices: Any = "auto"       # slices that do not belong to the scan (placeholder images in the stack) are found and
                                      # replaced from their neighbours; false = leave the stack as it is
    repair_max_run: int = 6           # longest run of consecutive foreign slices that is repaired
    # ------------------------------------------------------------ bones
    anatomy: str = "generic"          # "generic" | "knee" (femur, tibia, fibula, patella are recognised)
    bones: Any = None                 # names of the bones to analyse (default: all; knee: femur and tibia)
    merge_epiphyses: bool = True      # knee: join an epiphysis that the growth plate separates from its bone
    detach_fibula: bool = True        # knee: a fibula fused to the tibia is kept apart from it (and used as landmark)
    femur_towards: str = "auto"       # knee: "auto" (landmarks) or the mounting of the scans: +z -z +y -y +x -x (z = slice number)
    joint_end: str = "auto"           # which end of each bone faces the joint: "auto" (towards the neighbouring bone) | "start" | "end" | "none"
    n_bones: Any = 3                  # number of bones in the volume, or "auto" (= large separate components)
    bone_names: list = field(default_factory=lambda: ["humerus", "ulna", "radius"])
    bone_order: str = "volume"        # names are assigned by decreasing "volume" or by "length"
    label_coarse_factor: Any = "auto"  # integer down-sampling used to find the bones
    split_touching: bool = True       # separate bones that are fused in the segmentation
    min_bone_fraction: float = 0.02   # components smaller than this fraction of the largest are not bones
    min_bone_fragment: Any = "500vox"  # detached bone specks smaller than this volume are noise
    # --------------------------------------------------------- envelope
    closing_radius: Any = "15vox"     # must exceed the radius of the widest canal opening
    cap_truncated: bool = True        # put virtual lids where bones are cut by the volume border
    envelope_slice_fill: Any = "auto"  # seal sawn-open bones by filling cross-sections: "auto" (only if needed) | true | false
    slice_fill_min_gain: float = 0.03  # "auto": used if it encloses this much more void than the closing alone
    # ------------------------------------------------------------ pores
    macro_threshold: Any = "none"     # "none": analyse the whole internal pore space (trabecular bone);
                                      # number or "auto": pores wider than this are a separate macro void
                                      # (cortical-canal studies: marrow cavity vs. canals)
    thickness_cap: Any = "16vox"      # pore/bone radii up to this are measured at full resolution
    min_pore_volume: Any = "8vox"     # smaller void specks are treated as noise
    min_pore_diameter: Any = "3vox"   # thinner void films on the outer surface / cavity wall are artefacts
    min_pore_depth: Any = "4vox"      # open pores penetrating less than this are surface roughness
    min_opening_size: Any = "2vox"     # canal mouths smaller than this (square root of area) are ignored
    closed_pore_max_volume: Any = "150vox"  # closed pores up to this volume form the "closed pores" class
    edt_bias: float = 0.0             # voxels subtracted from local-thickness radii (see METHODS, calibration)
    # --------------------------------------------------------- skeleton
    skeleton_method: str = "lee"      # "lee" (scikit-image thinning) | "kimimaro" (TEASAR)
    presmooth: bool = True            # fill 1-voxel defects before thinning
    prune_factor: float = 1.5         # remove terminal branches shorter than factor*radius ...
    prune_min_length: Any = "3vox"    # ... or shorter than this length
    prune_iterations: int = 3
    tip_extension: bool = True        # add the tip radius to branches ending in a tip (thinning retracts tips)
    merge_junction_factor: float = 1.0  # merge junctions joined by a link shorter than factor*radius
    tangent_window: Any = "3vox"      # half window for local-tangent estimation
    longitudinal_max_angle: float = 30.0   # phi <= this  -> longitudinal
    transverse_min_angle: float = 60.0     # phi >= this  -> transverse (radial / circumferential)
    # ---------------------------------------------------------- network
    snow: bool = True                 # PoreSpy SNOW2 pore-network extraction
    snow_downsample: Any = "auto"     # SNOW2 grid: 1 = full resolution, 2, 3 ... = the same reduction for every bone (comparable);
                                      # "auto" = per bone from snow_max_voxels (bones of different size get different grids)
    snow_max_voxels: float = 6e7      # with "auto": larger pore bounding boxes are down-sampled for SNOW2
    snow_r_max: int = 4
    snow_sigma: float = 0.4
    flow_viscosity: float = 1.0e-3    # Pa s, only scales the hydraulic conductance
    # ------------------------------------------------------- morphometry
    n_axial_bins: int = 20
    n_depth_bins: int = 10
    n_sectors: int = 8
    region_axial_step: Any = "20vox"  # regional maps: slice thickness along the bone, measured from the joint end
    region_shell_depth: Any = "20vox"  # regional maps: "outer" zone = within this depth of the outer surface
    distance_cap: Any = "64vox"       # bone-to-pore distances are measured up to this value
    bone_topology: bool = True        # also compute Betti numbers / Conn.D of the bone phase
    surface_step: int = 1             # marching-cubes step size for surface areas
    # ---------------------------------------------------------- compute
    device: str = "auto"              # "auto" | "cpu" | "gpu"
    gpu_id: Any = None                # which GPU (0, 1, ...); None = the first visible one (a study assigns GPUs itself)
    gpu_tile: Any = "auto"            # largest side (voxels) of the cubic tiles of GPU distance operations; "auto" = from free memory
    gpu_memory_fraction: float = 0.6  # share of the GPU memory free at that moment that one operation may use
    gpu_wait: float = 60.0            # seconds to wait for a busy GPU before an operation is done on the CPU
    threads: int = 0                  # 0 = all cores
    chunk: int = 192                  # slab thickness for slab-wise operations
    scratch_dir: Any = None           # folder for memory-mapped scratch files (default: <output>/_scratch)
    max_bbox_voxels: float = 1.2e9    # safety: down-sample the analysis above this bbox size
    # ----------------------------------------------------------- output
    save_labels: bool = True
    save_thickness_map: bool = False
    make_3d: bool = True
    scene_max_points: int = 400_000          # points aimed at in network_3d.html, all bones together; a component is never drawn in part
    # --------------------------------------------------------- joint tunnels (additional analysis, `bonecanalnet tunnels`)
    # These settings do not change the analysis of a specimen; they are read by tunnels.py afterwards.
    analysis: str = "full"                   # "full": the whole pore network | "joint_tunnels": the same analysis on the joint tunnels only | "tunnels": tunnel tables only
    tunnel_network_windows: bool = False     # analysis: joint_tunnels - also take the windows (holes shorter than wide) into the pore space of the analysis
    tunnel_region_length: Any = None   # joint region: distance from the joint end of a bone, one number or {bone: number}
    tunnel_max_length: Any = None      # how far an entry is followed (default: 4 x closing_radius)
    tunnel_end_factor: float = 2.0     # the entry ends where its cross-section exceeds this many times the narrowest one ...
    tunnel_widening_factor: float = 4.0  # ... provided it goes on to reach this many times the narrowest one
    tunnel_min_diameter: Any = None    # narrowest cross-section that counts as resolved (default: min_pore_diameter)
    tunnel_min_aspect: float = 1.0
    tunnel_include_blind: bool = True        # also count the channels that enter at the joint and end in bone ("blind tunnels"), separately     # a tunnel is at least this many times as long as it is wide at its narrowest point; shorter = "window"
    tunnel_region_margin: float = 0.2  # openings up to this share beyond the region are measured too (sensitivity of the count)
    make_report: bool = True
    n_bootstrap: int = 500
    seed: int = 0

    # ------------------------------------------------------------------
    def vox(self, value) -> float:
        """Convert a length parameter to voxels."""
        if isinstance(value, str):
            v = value.strip().lower()
            if v.endswith("vox"):
                return float(v[:-3])
            return float(v) / self.voxel_size
        return float(value) / self.voxel_size

    def vox3(self, value) -> float:
        """Convert a volume parameter to voxels."""
        if isinstance(value, str):
            v = value.strip().lower()
            if v.endswith("vox"):
                return float(v[:-3])
            return float(v) / self.voxel_size ** 3
        return float(value) / self.voxel_size ** 3

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None):
        d = dict(d or {})
        for old_key, new_key in (("min_canal_diameter", "min_pore_diameter"), ("min_canal_depth", "min_pore_depth"),
                                 ("lacuna_max_volume", "closed_pore_max_volume")):
            if old_key in d:
                d.setdefault(new_key, d.pop(old_key))
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise KeyError(f"Unknown configuration keys: {sorted(unknown)}")
        # YAML reads "1.5e8" (no sign in the exponent) as a string: coerce numerics
        for f in fields(cls):
            if f.name in d and isinstance(d[f.name], str) and isinstance(f.default, (int, float)) \
                    and not isinstance(f.default, bool):
                try:
                    d[f.name] = type(f.default)(float(d[f.name]))
                except ValueError:
                    pass                       # a word such as "auto" where a number is the default
        return cls(**d)

    @classmethod
    def from_yaml(cls, path):
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def to_yaml(self, path):
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
