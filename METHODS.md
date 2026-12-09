# Methods

## 1. The problem

The input is a binary volume in which bone is 1 and everything else is 0. "Everything else" mixes the outside of the bones with the pore system inside them, and a volume may hold several bones that touch each other. Before any pore can be measured the pipeline has to decide, for every background voxel, whether it lies inside a bone and inside which one.

| Void | Where | What it is |
|---|---|---|
| exterior | outside the bones | air, soft tissue, joint space |
| pore network | inside a bone, connected | the tunnel system: inter-trabecular space and marrow cavity, or cortical canals |
| closed pores | inside a bone, small, unconnected | isolated pores; osteocyte lacunae if the resolution allows |
| macro void (optional) | inside a bone, wide | a cavity that should be kept apart from the network, e.g. the marrow cavity in a study of cortical canals |
| excluded | at surfaces | thin films, shallow surface pits and specks that are artefacts of segmentation or of the envelope |

Two analysis modes follow:

- **Whole pore space** (`macro_threshold: none`, the default). Everything enclosed by the bone is one pore system.
- **Network plus macro void** (`macro_threshold: <diameter>` or `auto`). Pores wider than the threshold become a separate compartment and the network is what remains. This is the mode for cortical canal networks, where the marrow cavity is not part of the object of study. Openings into the macro void, paths crossing the cortex and the flow model only exist in this mode.

## 2. Processing steps

### 2.0 From a raw CT scan to the bone mask (`ctseg.py`)

The input may be a binary segmentation (two grey values) or a raw CT reconstruction; `input: auto` tells them apart. For a raw scan the bone mask is derived first, with a threshold computed from that scan.

**Slices that do not belong to the scan** (`repair_slices`, for raw scans and for segmentations). When one image of a stack cannot be read, the stacking program writes a placeholder in its place: a blank image, an error text, another picture. Thresholded, it is a sheet of "bone" across the whole scan (in a real stack: one slice with 4.1 million bone voxels between slices with 61 000). Neighbouring slices of a real volume are nearly the same, so every slice is reduced to a coarse image and its mean absolute difference to the slice before it is compared with the usual value at that position (median over 51 slices). A run of up to `repair_max_run` (6) slices is foreign if the change into it and the change out of it both exceed 8 times the usual change, and the slices just before and just after the run agree with each other, so that the volume continues behind the run as if it were not there. The second condition keeps real abrupt changes, such as the flat cut of a sawn bone or the edge of a holder, which are a single jump. Foreign slices are replaced: grey values by linear interpolation between the slices before and after, a segmentation by the nearer of the two. The file is not changed; the log, `run.json` (`repaired_slices`) and the specimen report name the slices.

**Scanned region.** Reconstructions are often padded with a constant value: outside the reconstructed cylinder, or around a volume that was re-oriented. Padding is recognised as blocks of identical voxels connected to the border of the volume. It is left out of the histogram and later treated as a wall (2.2).

The wall must be the outside of the scanned region and nothing else. If a reconstruction clips air to the padding value, blocks of air inside the scan are constant too. The "wall" then floods the air, and whatever lies between a bone and the air (soft tissue, the surroundings of a speck of debris) is enclosed and counted as pore space. A scanned region is convex in every slice (a disc or a rectangle), so each slice of it is compared with its convex hull. If the region fills its hulls to at least 90 %, the wall is the outside of the hulls. If not, the constant value is not confined to the padding and no wall is used; bones cut by the scan are then closed by the lids on the faces of the volume and by filling their cross-sections (2.2). `run.json` records the outcome (`segmentation.scanned_region`).

**Noise filter.** A Gaussian filter is applied before thresholding (Bouxsein et al. 2010). Every filter also removes fine structure, so it should be as weak as the noise allows. With `denoise_sigma: auto` the noise level is measured from the high-pass residual of the scan, and the weakest filter between 0.5 and 1.2 voxels is chosen that puts the threshold at least five noise standard deviations away from bone and from the material next to it. `bonecanalnet study` measures all scans first and applies the strongest filter needed by any of them to all, so that every specimen is analysed at the same resolution.

**Threshold.** Air usually fills most of a scan, so Otsu's threshold on the whole histogram tends to separate air from everything else. The threshold is therefore computed in three steps:

1. Only voxels near dense material enter the histogram (blocks of 8 voxels that contain bone-like values, plus one block of margin).
2. The grey-value classes below bone are located as peaks of that histogram. Bone can border two materials: marrow or soft tissue in the pores, and air outside.
3. The threshold is put half-way between the bone peak and the peak of the class *next to bone on the grey scale* (`threshold_method: midpoint`, the "ISO-50" rule). This is the interface that defines the pore system. If bone borders only one material the choice is unambiguous.

Alternatives: `otsu` (Otsu's criterion on the same two classes) and `adaptive`, which uses for every voxel the midpoint between bone and the local background found within `adaptive_reach` voxels, so that bone/air and bone/marrow surfaces are both cut at half height. `adaptive` is more accurate for cleaned bones with marrow inside and bare outer surfaces, and less accurate when a thin film of tissue covers the bone. A number given as `threshold` fixes the grey value.

The record of each scan (`run.json`, `segmentation`) holds the threshold, the two peaks, their separability, the noise level and `threshold_relative`, the position of the threshold between the two peaks. The comparison of conditions tests whether these differ between conditions (4.4).

**Objects that are not bone.** A large object whose densest parts stay below the midpoint between threshold and bone peak (a sample holder that happens to exceed the threshold) is excluded and reported (`exclude_low_density_objects`).

**Check.** `figures/segmentation_qc.png` shows three sections with the outline of the mask and the histogram with the threshold. Look at it for every specimen: no automatic threshold can be trusted blindly.

**What a threshold cannot do.** A single threshold loses structures thinner than about two voxels and merges pores narrower than that. Descriptors of fine structure (connectivity, network length, junction counts) therefore depend strongly on resolution, noise and filter; see section 7.

### 2.1 Bone identification (`segment.find_bones`)

The volume is down-sampled by block averaging (`label_coarse_factor`, automatic) and 26-connected components are labelled. Components larger than `min_bone_fraction` of the largest one are bones.

`n_bones` is the number of bones in the volume: 3 for humerus, ulna and radius, 1 for a single bone. With `n_bones: auto` the number of large components is used.

**Bones that touch.** In the real scans the humerus and the ulna are one connected component: they are fused through a bridge a few voxels thick. When fewer components than `n_bones` are found, the pipeline separates them:

1. At full resolution the fused component is labelled as it is. The coarse grid marks a cell as bone if any of its voxels is bone, so two bones separated by a narrow joint space are often one piece on the coarse grid and separate at full resolution; the true pieces are then used as they are. Otherwise the largest piece is eroded by 1 voxel, then 1.5, 2, 3 … until it falls into at least two main pieces. A main piece has at least 5 % of the size of the largest piece; for a knee the limit is 15 %, because a fibula can reach 6 to 7 % of a femur and tibia that are joined by bone. The bridge and the thin trabeculae disappear first, while the shell of each bone stays in one piece. In the real scans a 1-voxel erosion leaves three pieces of 25, 12 and 6 million voxels, and the next largest fragment has 625 voxels. Erosions of 1.5, 2 and 3 voxels give the same three pieces.
2. Every bone cell of the fused component is given to its nearest piece.

If no erosion separates the component (a broad fusion), seeds are taken from a progressive erosion on the coarse grid and cells are assigned by distance through bone. `n_bones: auto` cannot detect fused bones: give the true number.

Each bone is then processed in its own padded bounding box. Names (`bone_names`) are assigned in order of decreasing volume, or decreasing length with `bone_order: length`. Check the names on the QC figures.

**Knee scans** (`anatomy: knee`). The two largest pieces are femur and tibia. If the second-largest piece has less than 15 % of the largest, femur and tibia are one piece and are separated as described above; smaller pieces that are separate at full resolution (fibula, patella, fabellae, ossified menisci) become pieces of their own as well. If no erosion yields two main pieces, the specimen is stopped with an error: it is never analysed with a fibula or patella under the name of a main bone. By default only femur and tibia are analysed (`bones`). All other pieces are kept apart from them and appear as "other bone".

Which of the two is the tibia is decided from landmarks, and the figure "Bones found in the scan" in each specimen report shows the result:

- *Fibula.* The long thin bone (elongation of at least 3). The main bone it runs along is the tibia. In rodents the fibula is fused to the tibia, and in a segmentation the two can be one piece. A fused fibula is found in the cross-sections along the array axis closest to the bone axis: a second outline with at most 35 % of the area of the main one, present over at least a quarter of the length of the bone and forming one elongated object. It is then detached (`detach_fibula`), so that the tibia never includes the fibula, whether the two touch in a given scan or not.
- *Patella.* The largest compact piece, accepted only if it is at least twice as large as the next compact piece and at least 2 % of the smaller main bone, and if it does not lie on the inner side of a bent knee. Fabellae, ossified menisci and fragments are of similar size among themselves, so a knee without a patella in the mask (displaced, fused or outside the scan) does not get a false one. The main bone next to the patella is the femur.
- *Mounting* (`femur_towards`). If all scans are mounted alike, the direction of the femur can be stated (for example `+z`: towards the last slices). It then decides the names, and a specimen whose landmarks contradict it is reported.

If no landmark is found and no mounting is given, femur and tibia are named by size and a warning asks for a check.

**Growth plates** (`merge_epiphyses`). In young animals, and in rodents at any age, the growth plate is not mineralised. In CT the epiphysis is then a piece of bone of its own, lying between its shaft and the joint. For each of the two main pieces, a further piece is taken as its epiphysis if it caps the joint-side end: its centre lies near the long axis of the main piece (within 0.75 of the bone radius at that end; the patella lies beside the bone and fails this), just beyond the end, closer than 0.6 radius to it, and it is at least 2 % of the main piece in size. The epiphysis is joined to its bone before the bones are named, and the bone is analysed as one object ("pieces: 2" in the QC table). The envelope then usually also encloses the growth plate itself, because `closing_radius` exceeds half its thickness. The plate is not mineralised and so counts as pore space: it appears as a band of high porosity at a fixed distance from the joint in the profiles and maps. Where the plate is thicker than twice the closing radius it stays outside, and the leak check may respond to it. Keep this in mind when reading results at that distance.

Detached bone specks smaller than `min_bone_fragment` are treated as segmentation noise and removed, because specks floating in the pore space distort every distance-based measure. Larger detached pieces are kept as "other bone" so they are never taken for pores.

### 2.2 Tissue envelope (`segment.tissue_envelope`)

The envelope separates inside from outside:

1. The bone is closed with a ball of radius `closing_radius`, which seals the mouths of the pore system. The closing is done by thresholding Euclidean distance transforms slab by slab, so its cost does not depend on the radius.
2. Where the scan cuts through a bone, a virtual lid (the 2D-filled cross-section) is placed on that face (`cap_truncated`).
3. Every background voxel that cannot be reached from the border of the bounding box is inside, provided the enclosed region touches the analysed bone. A pore space is bounded by its bone: a pocket between the wall of the scanned region and a speck of debris, or the inside of anything that is not this bone, is left outside. Everything the closing of the bone encloses touches the bone, so nothing of the pore system is lost by this rule.

**Bones that are not closed shells.** Knee scans show only part of each bone:

- A bone that leaves the scanned region is closed by the wall formed by the padding (2.0). The wall is extended by three voxels, because the noise filter dims the last voxels of a bone at the edge of the scan.
- A bone that was sawn off inside the scan has an open marrow cavity, far wider than any closing ball. In sections perpendicular to the long axis the cortex is still a closed ring, so the sections along the array axis closest to the bone axis are filled in 2D (`envelope_slice_fill`). With `auto` this is applied only if it encloses at least 3 % more void than the closing alone, which leaves closed bones untouched. If the cut is oblique, a wedge at the open end stays outside.

`closing_radius` must exceed the radius of the widest opening of the pore system. If it is too small, the part of the pore system behind that opening is reached from outside and lost. If it is too large, concavities of the outer surface are bridged and counted as pores.

**Leak check.** On a coarse copy of each bone the enclosed void is computed for `closing_radius` and for 1.5 times that value. A sealed bone gains almost nothing; a leak shows as a jump. If the gain exceeds 3 % a warning is issued and the value is written to the report (`envelope growth`). The check repeats every sealing step of the envelope: the solid edge of the scanned region, the filled cross-sections and the lids on the faces of the volume.

### 2.3 Pore classification (`segment.classify_pores`)

**Local thickness of the whole void.** For every void voxel the pipeline computes the radius of the largest sphere that fits in the void and contains the voxel (section 2.4). All later decisions use this map.

**Macro void** (only if `macro_threshold` is set). Voxels with local diameter above the threshold form the macro void. With `auto` the threshold is placed in the widest empty gap of the pore-size spectrum; if there is no gap, Otsu's criterion is used with a warning, and a unimodal spectrum is not split. The spectrum is drawn in `figures/pore_size_spectrum.png` in every mode. In trabecular bone it is continuous from the smallest pores to the marrow cavity, which is why the default does not split it.

**Films.** Closing with a digital ball leaves layers one or two voxels thick in the concave steps of the outer surface. Void that is thinner than `min_pore_diameter`, lies next to the exterior or macro void, and is connected to it through such thin voxels is excluded.

**Components.** The remaining void is labelled (26-connectivity):

| Class | Rule |
|---|---|
| noise | volume < `min_pore_volume` |
| surface roughness | open to the exterior or macro void, and nowhere deeper than `min_pore_depth` |
| closed pores | not connected to the exterior or macro void, and volume ≤ `closed_pore_max_volume` |
| pore network | everything else |

### 2.4 Pore diameter and bone thickness (`backend.local_thickness_sparse`)

Pore diameter is the local thickness of Hildebrand & Rüegsegger (1997). In trabecular bone the same quantity is called trabecular separation (Tb.Sp); applied to the bone phase it gives the bone thickness (B.Th; Tb.Th where the bone is trabecular).

It is computed with the fast algorithm of Dahl & Dahl (2023), organised so that a volume of 5 × 10⁸ voxels fits in a few GB:

- Radii up to `thickness_cap` (16 voxels) are computed at full resolution, block by block, from the distance transform capped at that value. This is exact, because any voxel covered by a larger sphere is also covered by a sphere of the cap radius. Each block carries a halo of twice the cap plus two voxels: one cap for the spheres that reach into the block, and one cap plus one for the distances at their centres. With this halo the result is the same however the volume is cut into blocks (CPU slabs or GPU tiles).
- Where the result reaches the cap, the radius is taken from a second pass on a lattice of every second or third voxel, using exact distances sampled on that lattice (the scaled algorithm of Dahl & Dahl). Its error is below one coarse voxel.
- Values are stored only at pore voxels, never as a full float volume.
- The inner loop is compiled and multi-threaded (numba) and visits only voxels that can still change.

Distances are measured to the nearest bone voxel, so pore radii do not shrink at the mouths. In macro-void mode the network is measured on its own, so that spheres centred in the cavity do not inflate the pores that open into it.

### 2.5 Skeleton (`skeleton.py`)

**Mouths.** Every opening of the pore network to the exterior (and to the macro void) is found on the voxels as a patch of pore voxels adjacent to it. Mouth count and area are reported, but they depend on where the envelope closes the bone. Compare them only between specimens analysed with identical settings.

**Thinning.** The pore mask is reduced to a one-voxel-wide medial skeleton by the topology-preserving thinning of Lee et al. (1994) (scikit-image). A short line leaving the pore space through each mouth anchors the skeleton, so it runs to every opening; plain thinning retracts tips by one radius and gives no branch for a short side opening. TEASAR (Sato et al. 2000; `kimimaro`) is available with `skeleton_method: kimimaro`, but it produces trees and loses the loops of the network.

**Graph.** `skan` (Nunez-Iglesias et al. 2018) turns the skeleton into a graph of junctions, end points and branches. skan normally builds several index volumes of the size of the image, which would need tens of GB here. The pipeline instead assembles the voxel adjacency from the coordinates of the skeleton voxels and passes it to skan's path-graph constructor.

**Cleaning.** Terminal twigs shorter than `prune_factor` × the pore radius at their junction are removed, except twigs that end at a mouth. Junctions joined by a link shorter than the local radius are merged, because a wide junction thins to a cluster of junction voxels.

**Branches and junction links.** After cleaning, the centre-line consists of two kinds of paths. *Branches* are the rows of `branches.csv`: they have a length, a diameter and a direction, and all branch statistics refer to them. *Junction links* are the short paths that were merged into a junction: they lie inside a wide part of the pore space, are not counted as branches, but are the physical connection between the branches that meet there.

**What the viewer shows.** `network_3d.html` and the VTK files show the whole centre-line, branches and junction links, so a connected component is one connected object on the screen. A junction link takes the colour of its local diameter and radial position and of the component it connects; in the orientation view it is grey, because it has no direction of its own. In the VTK files the cell attribute `is_branch` tells the two apart. If the scene needs more points than `scene_max_points`, paths are first drawn with fewer points, in the end as straight lines between their two ends, which keeps every connection exact; only if that is not enough, whole small components are left out, and the scene says so. `bonecanalnet view <folder>` writes the scene and the VTK files of analysed specimens again from their tables, without repeating the analysis.

**Two length descriptors.** The whole-bone network length (`Po.Le_total`, `Po.Le_density`) is the sum of the branch lengths, so it does not include the junction links and depends on the merging rule. The regional length density (profiles, maps, standard stretch) is computed from all points of the centre-line and includes them. Each is computed in the same way for every specimen, so each can be compared between conditions, but the two are different quantities and their values differ by the share of the junction links.

**Branch geometry.** Length along a sub-voxel-smoothed path; chord and tortuosity; radius statistics from the local thickness, ignoring the parts inside a junction; orientation (2.6); radial position between bone axis and outer surface; axial position; angular sector.

**Reading the skeleton of trabecular bone.** The pore space of spongy bone is a foam of connected chambers, not a set of tubes. Its skeleton is a dense mesh. In such a mesh the *counts* of nodes and branches and the per-branch statistics depend on the pruning and merging rules, and should be compared only between specimens analysed with identical settings. The number of loops, connectivity density, the orientation distribution and the size distributions do not depend on those rules. The regional length density depends on the pruning rule only; the whole-bone network length also on the merging rule (see "Two length descriptors" above). For the "chambers and windows" view of the same pore space, see the SNOW2 network (2.7).

### 2.6 Orientation (`orientation.py`)

A local anatomical frame is defined for each bone: the long axis is a cubic centre-line through the centroids of the filled cross-sections, so bowed bones are handled. Following Pratt & Cooper (2017), every skeleton point gets φ, the angle to the long axis (0° longitudinal, 90° transverse), and θ, the angle within the transverse plane (0° radial, 90° circumferential). Length fractions are reported for four classes: longitudinal (φ ≤ 30°), radial and circumferential (φ ≥ 60°, split at θ = 45°) and oblique. A length-weighted orientation tensor gives the degree of anisotropy and the principal direction; the Bingham statistic tests against isotropy.

Orientation is evaluated per skeleton point. If a bone piece is not elongated (`bone_elongation` < 1.5) the long axis is poorly defined and a warning is issued.

### 2.7 Network analysis (`network.py`)

- **Graph descriptors.** Branches, junctions, end points, connected components, independent loops (E − N + C), junction degree, densities per tissue volume, share of the largest component.
- **Topology on the voxels.** The Euler characteristic is counted on the cubical complex, giving Betti numbers β₀ (components), β₁ (tunnels) and β₂ (enclosed cavities) of the pore space, and connectivity density β₁ / Ti.V (Odgaard & Gundersen 1993). The same is computed for the bone phase (`B.Conn.D`), which is the classical trabecular connectivity density. Voxel-based β₁ and graph-based loop count are independent computations.
- **PoreSpy SNOW2.** The pore space is partitioned by marker-based watershed into pore bodies separated at constrictions (Gostick 2017), giving pore and throat diameters, coordination numbers and a throat/pore ratio. Tables can be loaded into OpenPNM. SNOW2 needs several full-size label and distance volumes, so bounding boxes above `snow_max_voxels` are down-sampled first (`snow_downsample` records the factor); its sizes are then coarser than those of the local-thickness map.
- **Macro-void mode only.** Components and shortest paths joining the outer surface and the macro void, their bottlenecks, and a Poiseuille network model giving a hydraulic conductance. The model is a comparative index of geometry, not a prediction of blood flow.

### 2.8 Voxel morphometry (`morphometry.py`)

Volumes and fractions; pore, bone and envelope surface by the Cauchy–Crofton formula with 13 directions (Legland et al. 2007); pore diameter and bone thickness distributions; distance from bone to the nearest pore and to the nearest free space; box-counting dimension; closed-pore number, volume and shape; and profiles along the bone, from axis to surface, and around the bone. Each profile bin holds porosity, bone fraction, network length density, mean pore diameter and the longitudinal share of the network.

### 2.9 Anatomical coordinates and regions (`orientation.py`, `regions.py`)

To say *where* in a bone two conditions differ, every specimen must be divided into the same regions, whatever its position in the scanner and whichever side it comes from.

| Coordinate | Definition | Setting |
|---|---|---|
| Distance from the joint | along the long axis, from the end of the bone that faces the neighbouring bone. Physical units, not a fraction of the length, because the scan cuts the shaft at an arbitrary place. | `region_axial_step`, `joint_end` |
| Sector around the bone | angle around the centre-line, from a reference direction. Knee: 0° = anterior, positive towards lateral. With both known, sectors mean the same in left and right knees. | `n_sectors` |
| Depth zone | "outer" = within `region_shell_depth` of the outer surface (cortical shell, subchondral bone); "inner" = deeper. | `region_shell_depth` |

**Front and side of a knee.** *Anterior* is the side of the patella. Without a usable patella it is the outer side of the bent knee: seen from either bone, the other bone lies behind, so anterior is the direction away from it. This is used only if the long axes of femur and tibia form an angle of at least 25°; in a nearly straight knee the direction is not reliable. *Lateral* is the side of the head of the fibula (the fifth of the fibula nearest to the joint; its shaft lies almost directly behind the tibia). Which side of each bone's frame that is, is decided once per specimen from femur and tibia together, because for a single bone the evidence can be weak. The result is recorded as `handedness` (+1 or -1): knees of the same side of the body have the same value. Which value means "left" depends on how the scanner stores the stack, so it is not named.

How the sector reference was obtained is recorded per bone (`frame_quality`): `anatomical` (front from the patella, side from the fibula), `anatomical (anterior from the bend of the knee)`, `anterior only` (left and right not resolved), `relative to neighbouring bones`, or `scanner`. Profiles along the bone do not depend on it.

For every region the table `tables/regions.csv` holds sums (voxel counts, summed diameters, network length), so regions can be merged later without bias. Regional descriptors: bone volume fraction, porosity, pore diameter, bone thickness, network length density, junction density. The envelope surface of each bone is stored with the coordinates of its vertices (`network/<bone>_surface_regions.npz`); it is the canvas of the 3D maps.

Regions are defined by distance, not by landmarks inside the bone. Bones of different size are therefore compared at equal distances from the joint, not at homologous anatomical sites (section 7).

## 3. Descriptors

Lengths are in the unit of `voxel_size`.

| Key in `summary.csv` | Meaning |
|---|---|
| `TV`, `BV`, `BV/TV` | envelope volume, bone volume, bone volume fraction |
| `Po.V`, `Cl.V`, `Ma.V` | volume of the pore network, of closed pores, of the macro void |
| `Ti.V` | tissue volume, TV − Ma.V (equals TV in whole-pore mode) |
| `Po.V/Ti.V`, `Cl.V/Ti.V`, `Po.tot` | network porosity, closed porosity, total porosity |
| `excluded_void_V` | films, surface roughness and noise |
| `Po.S`, `Po.S/Po.V`, `BS`, `BS/BV`, `Ps.S` | pore surface, bone surface, outer envelope surface |
| `Po.Dm_*` | pore diameter, volume-weighted local thickness (mean, sd, median, p05, p25, p75, p95, max) |
| `B.Th_*` | bone thickness, volume-weighted local thickness |
| `Po.Dm_skel_*` | pore diameter along the skeleton, length-weighted |
| `Po.Dm_equiv` | 2·√(Po.V / (π·Po.Le)), a calibre estimate independent of local thickness |
| `dist_to_pore_*`, `dist_to_supply_*` | distance from bone voxels to the pore network / to any free space, up to `distance_cap` |
| `Po.euler`, `Po.b0`, `Po.b1`, `Po.b2`, `Conn.D` | topology of the pore space |
| `B.b0`, `B.b1`, `B.b2`, `B.Conn.D` | topology of the bone phase |
| `Po.fractal_dim` | box-counting dimension of the pore space |
| `N.Cl`, `N.Cl/BV`, `Cl.V_mean`, `Cl.elongation_mean` | closed pores |
| `N.branches`, `N.junctions`, `N.ends_blind`, `N.network_components`, `N.loops` | graph counts |
| `Po.Le_total`, `Po.Le_density`, `Po.Le_mean`, `Po.Le_median` | network length, length per tissue volume, branch length |
| `junction_degree_mean`, `loops_per_junction`, `largest_component_length_fraction` | connectivity |
| `tortuosity_*`, `radius_cv_mean`, `aspect_ratio_median` | branch shape |
| `orient_frac_*`, `phi_mean`, `orient_DA`, `orient_FA`, `orient_principal_phi` | orientation |
| `radial_pos_mean` | mean radial position of the network (0 bone axis, 1 outer surface) |
| `N.mouths_periosteal`, `mouth_area_periosteal`, `surface_porosity_periosteal` | openings to the outer surface, found on the voxels |
| `N.openings_periosteal` | openings reached by skeleton tips |
| `snow_*` | PoreSpy SNOW2 network |
| `N.openings_endosteal`, `N.transcortical_*`, `hydraulic_conductance` | macro-void mode only |
| `bone_length`, `bone_elongation`, `macro_threshold` | quality-control values |

The descriptors of the joint tunnels (`tunnels.csv`, `tunnel_summary.csv`) are listed in 9.3 and 9.7.

## 4. Statistics

### 4.1 Within one volume (`stats.py`)

Branches of one specimen are not independent observations. Uncertainty is therefore estimated by a spatial block bootstrap (axial × angular blocks of the bone), and comparisons between the bones of one specimen report Cliff's δ as the effect size. Rank tests are given for completeness; with 10⁵ branches any difference is "significant".

*Reading the between-bone table.* Cliff's δ is the probability that a branch of the first bone has a larger value than a branch of the second, minus the reverse: 0 means no difference, ±1 complete separation. The usual reading is |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, otherwise large (Romano et al. 2006); the table gives it in the column `magnitude`. Each pair of bones has one Mann–Whitney row (statistic U, p-value, Holm-adjusted p over the pairs). One Kruskal–Wallis row per property tests all bones at once (effect size ε²); it belongs to no pair, so its cells for the second bone, the magnitude and the Holm-adjusted p are empty. An empty cell (a dash in the report) is never a failed computation.

Also written: descriptive statistics, distribution fits ranked by AIC, Spearman correlations and the Bingham test.

### 4.2 Across volumes (`cohort.py`)

The specimen is the unit of observation.

**Consistency checks come first.** A cohort is only comparable if every specimen was analysed the same way:

- All specimens must contain the same bones. If not, the analysis stops and lists the bones of each specimen. With `--allow-missing` only the bones present in all specimens are compared.
- The settings that define the pore space (`voxel_size`, `closing_radius`, `macro_threshold`, the size thresholds, skeleton settings) are read from each `run.json`; any difference is reported.
- The size ranking of the bones is compared between specimens; a specimen with a different ranking probably has swapped bone names.

**Tests.** Per bone and for the whole specimen: permutation test on the difference of means (exact when the number of label permutations is small), Welch's t-test and Mann–Whitney for reference, Hedges' g with a bootstrap interval, Benjamini–Hochberg control across descriptors. More than two groups: ANOVA, Kruskal–Wallis, η². Linear mixed models with a random specimen intercept are used where several bones or many branches per specimen enter one model; with one bone per specimen the bone term is dropped. Whole distributions are compared by Wasserstein distance and PERMANOVA (Anderson 2001). PCA and a z-score heat-map give the multivariate overview.

Studies with a single bone per specimen work the same way; the bone itself is the "whole specimen".

### 4.2a The same stretch of bone in every specimen (`study.standard_region`)

A scan ends where the field of view or the saw cut ends, so each specimen includes a different length of shaft. Descriptors of the whole piece (volumes, mean pore diameter, connectivity, network length) then describe different stretches of bone: more shaft means a larger share of marrow cavity and cortex.

For every specimen and bone the regional table gives the tissue in each slice along the bone. Going back from the far end, slices are dropped while they hold less than 90 % of the tissue of the slice before them: these are the partial cross-sections of an oblique end. The *standard stretch* of a bone runs from its joint end to the shortest complete length among all specimens of the study. Its descriptors (bone volume fraction, porosity, pore diameter, bone thickness, network length density, junction density) are computed from the regional sums and compared between conditions with the same tests as the whole-bone descriptors (4.3). The reports show them first and list the scanned length of every bone.

The profiles, maps and regional tests are anchored at the joint, so the scanned length does not shift them. The partial cross-sections at the cut end of each bone are left out of them as well: a slice that holds only part of a cross-section in some specimens would otherwise compare different amounts and different sites of tissue.

### 4.3 One condition (`bonecanalnet describe`)

For each condition: mean, standard deviation, coefficient of variation and 95 % confidence interval of every descriptor, per bone and for the whole specimen; bones of the same specimen compared by a paired sign-flip permutation test; profiles of the regional descriptors along the bone with confidence bands, and a test of the difference between the third of the analysed length nearest the joint and the farthest third (sign-flip test on the specimen values); regional means and between-specimen variation, as unrolled maps and as an interactive 3D map; Spearman correlations between descriptors across specimens (five specimens or more); specimens whose robust z-score exceeds 3.5.

### 4.4 Two conditions (`bonecanalnet compare`)

**Whole-bone descriptors.** Difference of means in percent of the reference condition with a bootstrap 95 % interval, Hedges' g, and a permutation p-value (exact when the number of relabelings is small); Benjamini–Hochberg q-values per bone. Equivalence is tested by two one-sided Welch tests (Lakens 2017) within ± `--equivalence` percent of the reference mean (default 10 %); its p-values are corrected like the others (Benjamini–Hochberg per bone, `q_equivalence`). Each descriptor gets a verdict:

- *different*: q < 0.05;
- *different, but within the margin*: q < 0.05 and equivalence shown. The difference is statistically clear and smaller than the margin; whether it matters is a biological question;
- *similar*: equivalence shown (corrected, at least three specimens per condition) and no difference shown;
- *inconclusive*: neither. The data are compatible with a difference and with none.

"Not significant" is never reported as "similar". The margin is a choice of the user and should be set before looking at the results; 10 % is a default, not a biological statement.

**Regions.** The same comparison is made for every region, at four levels: slices along the bone (all sectors), slices by depth zone, slice × sector maps, and maps by depth zone. Only regions present with enough tissue in every specimen are tested. Thousands of tests need a correction that respects the correlation between neighbouring regions: the permutation distribution of the largest |t| over all regions of a map (Westfall & Young 1993; Nichols & Holmes 2002) gives a corrected p-value per region that controls the chance of *any* false positive in that map. Three corrected p-values are written for every region, each for a wider family:

1. `p_fwe`: over the regions of its own map (one bone, one descriptor). This is what the triangles of the profiles and the outlines of the maps show.
2. `p_fwe_all_maps`: over all regions of all bones and descriptors at that level (largest |t| over all of them, same relabelings).
3. `p_fwe_global`: the second, divided by the share of the 5 % error rate given to that level (Bonferroni with fixed shares, column `alpha_share`): one half for the slices along the bone, one sixth for each of the three finer levels. The slices along the bone are the primary regional analysis: the largest regions, the best-behaved statistics, and the first question of a study (at which distance from the joint do the conditions differ?). The finer levels localise a difference by depth and side. The shares add up to 1, so the error rate holds whatever the dependence between the levels. The largest statistic is not taken over all levels at once because the finest level, with many small regions, has the heaviest-tailed statistics and would set the bar for the coarse levels, where real effects are easiest to detect.

The key findings call a regional difference firm only if `p_fwe_global` < 0.05: the chance of one or more false firm findings in the whole regional analysis of a study is then at most 5 %. A region that passes only the first step is listed as needing confirmation, with the number of maps tested, 5 % of which are expected to show such a region by chance. This follows the logic of statistical parametric mapping of bone (Carballido-Gamio et al. 2017), applied to anatomical regions instead of registered voxels.

**Along the bone.** The near-joint minus far contrast of each specimen (4.3) is compared between conditions. This tests directly whether a difference is concentrated at the joint.

**Segmentation.** Threshold, bone peak, their relative position and separability are compared between conditions. A different bone peak points to different mineral density or scan settings and is flagged, because a threshold that follows the bone peak removes such a difference from the structure descriptors only approximately.

**Sample size.** With n₁ and n₂ specimens the smallest possible permutation p-value is 1 / C(n₁+n₂, n₁) (2 / C for equal groups). With three specimens per condition it is 0.1: nothing can reach 0.05. The report states this limit.

### 4.5 Maps (`maps3d.py`)

`difference_map_3d.html` shows the bones of one specimen of the reference condition in 3D. Each surface patch is coloured by the result of its region: difference in percent, effect size, or the mean of either condition, for the full thickness or one depth zone. The view can be restricted to regions significant after correction. Hovering gives the numbers of the region. The same results are drawn as unrolled maps (distance from the joint × sector) in the report. The surface shows the regions, not the measurement: the value of a patch belongs to the whole wedge of bone beneath it (or to its outer or inner zone).

## 5. Comparison with a reference pore segmentation (`evaluate.py`, `bonecanalnet evaluate`)

If a separate segmentation of the pore system of a scan exists, drawn by hand or made by another method, `bonecanalnet evaluate <result folder> <pores.tif>` compares a finished run with it. The reference is never an input of the analysis. Two comparisons are made:

- **Voxel by voxel.** Dice coefficient, precision and recall of the analysed pore space against the reference pores, per bone.
- **Descriptor by descriptor.** The whole analysis is repeated with the reference pores in place of the pore space derived from the bone mask, so that both sets of descriptors come from the same measuring code, and the two are listed side by side.

Counts of openings and of small unconnected components agree least in such a comparison, because they depend on the outline of the envelope (section 7).

## 6. Computing

- **Memory.** The state of a bone is one byte per voxel of its bounding box (a label volume) plus sparse arrays over the pore voxels. Float volumes exist only slab by slab. The 32-bit label volumes needed for connected components are written to memory-mapped scratch files (`scratch_dir`, default `<output>/_scratch`, removed afterwards). Uncompressed TIFFs are memory-mapped.
- **CPU.** Distance transforms (`edt`), local thickness (numba) and slab loops use all cores; thinning and component labelling are single-threaded.
- **GPU.** With CuPy (`device: gpu` or `auto`) the distance transforms, the morphology built on them and local thickness run on the GPU.
  - *Tiles.* The GPU distance transform of CuPy and cuCIM (parallel banding algorithm, Cao et al. 2010) pads its input to a cube of the longest side. BoneCanalNet cuts every distance operation into near-cubic tiles of 256 to 768 voxels per side, each with a halo of the reach of the operation (radius, distance cap, or twice the thickness cap) plus one voxel. A distance transform restricted to a block is exact for all distances smaller than the halo, so the tiled result equals the undivided one. Thresholds and caps are applied on the GPU and only the core of a tile is copied back.
- **Processes and several GPUs.** A study or batch analyses every specimen in a new process (start method "spawn"). The process gets its own CUDA session and is bound to one GPU through `CUDA_VISIBLE_DEVICES`, set before any GPU library is loaded. When it ends, the operating system releases its GPU and host memory, so nothing carries over from one specimen to the next. With N GPUs, N workers run at the same time and share the processor cores. A worker that dies is started once more on its GPU and then once on the CPU. The scheduling process never opens a GPU session; it lists the GPUs through `nvidia-smi`.
- **Batch.** `bonecanalnet batch` runs specimens one after another or several at a time (one process each), continues when one specimen fails, and writes a manifest with the status and the bones found for each.
- **The joint tunnels** (section 9) run on the CPU, after the specimens, from their saved results; they take seconds to about a minute per scan.

## 7. Limitations

- **Fine-structure descriptors depend on image quality.** Conditions can be compared only if all scans share voxel size, scan settings, reconstruction and filter. Values are not comparable with those from a different segmentation of the same bones.
- **One threshold per scan.** Bone that is less mineralised is segmented thinner. A difference in "bone thickness" between conditions can partly be a difference in mineralisation; the comparison of bone peaks (4.4) indicates when to suspect this.
- **Regions are distances, not anatomy.** If the bones of two conditions differ in size, a region at 3 mm from the joint is not the same anatomical site in both.
- **Regional tests need specimens.** A map has hundreds of regions; after correction only large, consistent differences are significant with five or six specimens per condition. The profiles along the bone have far fewer tests and more power.
- **Knee anatomy is recognised by rules** (size, elongation, neighbourhood, bend of the knee; 2.1). Check the figure "Bones found in the scan" of every specimen. Joints deformed by disease, fused bones or other species can mislead the rules; `femur_towards` fixes the names if the scans are mounted alike.
- **The pore space is everything inside the bone that is not mineralised**: marrow spaces between trabeculae, the marrow cavity of the shaft, vascular canals, and in growing or rodent bone the growth plate, which is cartilage. With `macro_threshold: none` the marrow cavity is part of the pore network and dominates mean pore sizes wherever the shaft is included.
- **Down-sampling changes fine-structure descriptors.** Analyse all specimens of a study at the same resolution.
- Results are only as good as the binary segmentation. Pores narrower than about three voxels are not resolved.
- **Statistics do not replace design.** The tests assume that the specimens of a condition are independent animals and that scans of both conditions were acquired and reconstructed alike. Two knees of one animal, or conditions scanned in separate sessions with different settings, violate this and the p-values are then too small. The descriptors are many and partly redundant; the corrected p-values control errors within the families stated in 4.4, not over everything a reader may look at. A finding of an exploratory study should be confirmed in an independent set of animals.
- Calibre accuracy is limited by voxelisation to about ±0.2 voxel in radius.
- Node and branch counts of trabecular networks depend on the cleaning rules (2.5).
- Counts of openings (`N.mouths_*`, `N.openings_*`) and of small unconnected components (`Po.b0`, `N.network_components`) depend on the envelope. About a third to a half of the small components found on the real scan are surface pockets sealed by the closing ball (0.1 % of the pore volume). Use the share of the largest component to describe connectivity.
- **SNOW2 results are defined by their grid.** The watershed separates pore bodies that are more than `snow_r_max` voxels apart, so a coarser grid gives fewer, larger pores. The values can be compared only between bones computed on the same grid: set `snow_downsample` to one number for a study. With `auto` the grid follows the size of each bone (`snow_max_voxels`), and a study then leaves the SNOW2 descriptors out of its comparisons if the factors differ.
- Bone names are assigned by size and must be checked; the cohort module only flags inconsistent rankings.
- The envelope assumes that each bone is a closed shell apart from openings smaller than `closing_radius`. Where an opening is wide, the boundary of the pore system is the surface of the closing ball, which is a convention; the reference segmentation draws it slightly differently, a difference of 0.03 % of the pore volume on the real humerus.

## 8. Tunnels marked by hand against the analysis (`compare_tunnels.py`)

A script of its own, outside the pipeline. It takes a label volume in which somebody marked tunnels (0 = nothing; 1, 2, … = one number per tunnel) and the result folder of the specimen. It changes nothing in that folder and analyses nothing again.

**Grid.** The label volume must have the shape of the analysed scan, or that shape times a whole factor if the analysis was down-sampled; the factor is found from the two shapes (`--factor` sets it). `--offset` gives the position of a cropped label volume in the scan. A marked voxel is compared with the analysed voxel that holds it.

**Against the whole pore network** (`--mode network`, the default). For each marked tunnel: the class that the analysis gave to its voxels (pore network, bone, exterior, …); the centre-line of the analysis inside it (points within `--tolerance` analysed voxels of it), its length, the branches of `branches.csv` it belongs to and the pore diameter measured there; and the share of the marked tunnel's own centre-line along which the analysis has a centre-line. Verdict:

- *captured*: at least 80 % of the marked voxels are pore network, and a centre-line of the analysis follows at least 70 % of the marked tunnel;
- *partly captured*: the marked volume is pore network but no centre-line follows it (it is part of a wider pore whose centre-line passes elsewhere), or only part of it is pore network (at least 40 % of the voxels, or a centre-line along 40 % of it);
- *not captured*: otherwise; the class that holds most of the marked volume is given as the reason.

**Against the joint tunnels** (`--mode tunnel`). The pore space is restricted to the entries of the joint tunnels and blind tunnels of section 9 (`joint_tunnels/tunnel_labels.tif` and `blind_tunnel_labels.tif`; with `--windows` also the windows), and the centre-line to its points inside these entries. All other pore space counts as "pore space outside the tunnel entries". For each marked tunnel the entries it overlaps are listed with their numbers in `tunnels.csv`, and for each: the share of the marked volume inside the entry, the share of the entry inside the marked volume, and the Dice coefficient on the grid of the analysis. Verdict:

- *captured*: at least half of the best entry lies in the marked volume, or at least half of the marked volume lies in that entry;
- *partly captured*: the same from one fifth;
- *not captured*: otherwise.

The overlap is judged from either side because a volume marked by hand is rarely the entry itself: it tends to reach into the space behind the channel (9.5). The specimen must have its tunnel analysis (section 9).

**Both** (`--mode both`) runs the two comparisons. They answer different questions: a marked tunnel can be a counted joint tunnel and still be only partly captured by the whole network, when it is the mouth of a wider pore whose centre-line passes elsewhere. The thresholds of the verdicts are conventions and are stated in each report.

Each comparison writes `report.html` (verdicts, numbers, figures and the link to the 3D view), `tunnel_overlay_3d.html`, three sections through every marked tunnel, an overview of the positions and `tunnel_summary.csv`.

## 9. Joint tunnels (`tunnels.py`, `bonecanalnet tunnels`)

An additional analysis. It reads the results of a finished specimen (compartment labels, centre-line, bone surfaces with their distance from the joint end) and writes into a folder of its own, `joint_tunnels`. Nothing of the main analysis is computed again or changed, and the main analysis does not depend on it.

### 9.1 The question

Where does the pore system of a bone open onto its surface in the joint, and what does each of these entries look like? Only the entry matters: the channel from the surface through the bone wall up to the point where it opens into the wider pore space behind it. What the channel connects to further inside is the subject of the main analysis, not of this one.

### 9.2 Definitions

**Joint region.** The surface of a bone within `tunnel_region_length` of its joint end, measured along the long axis of the bone. This is the distance that the regional maps use (2.9), so a tunnel and a map region at "600 µm from the joint end" are at the same place. One length per bone can be given: in the murine knee the epiphysis of the femur is longer than that of the tibia. The length is the one setting that must be chosen for a study; it has no default.

**Opening.** A patch of pore-network voxels that touch the exterior, connected through faces, edges or corners, with at least `min_opening_size`² voxels: the definition of the main analysis (2.5).

**Entry.** From an opening the pore space is followed inward by distance *through the pore space* (geodesic distance from the opening patch; steps to the 26 neighbours cost 1, √2 or √3). The pore voxels at a distance between k and k + 1 voxels form shell k; the number of voxels of a shell is the cross-section of the pore space at that depth, and 2·√(area/π) its equivalent diameter. The sequence of cross-sections is smoothed with a median over three shells.

- Going inward, the smallest cross-section met so far is the *throat*.
- The channel has opened into a wider space when the cross-section reaches `tunnel_widening_factor` (4) times the throat on two shells in a row. Four times the area is twice the diameter.
- The entry then ends at the last shell before that point whose cross-section is at most `tunnel_end_factor` (2) times the throat.

Two factors are used on purpose. The larger one decides *whether* the channel opens into something wider; the smaller one decides *where* the channel proper ends. A single factor would either cut channels at every irregularity or include part of the marrow space. A throat smaller than the smallest cross-section the scan resolves is taken as that cross-section in these comparisons, so that a thread one or two voxels wide cannot appear to widen by noise.

The method works on the voxels of the pore space, not on the skeleton. It therefore does not depend on the pruning and merging rules of the centre-line (2.5), and it has no absolute size threshold: each channel is delimited relative to its own narrowest point.

**Kinds of entry.**

| Kind | Rule |
|---|---|
| through | the cross-section reaches four times the throat within `tunnel_max_length` |
| blind | the pore space ends before that (the entry ends in bone) |
| continues | neither within `tunnel_max_length` (a narrow channel that runs on, for example a cortical canal) |
| surface channel | blind or continuing, and another opening lies inside it: a groove covered by the envelope |
| wide opening | opening wider than four times `closing_radius`; not followed |

**Tunnel and window.** A *through* entry is a *tunnel* if its length is at least `tunnel_min_aspect` (1) times its throat diameter: it travels through bone for at least its own width. A shorter one is a *window*: a hole in a wall that is thinner than the hole is wide. Both perforate the bone and both are counted, separately. In bone with a thin shell, as in arthritic joints, most perforations are windows.

**Joint tunnel, joint window.** A tunnel or window whose opening lies in the joint region and whose throat is at least `tunnel_min_diameter` wide (default: `min_pore_diameter`, three voxels). Narrower channels are listed as "narrower than the scan resolves" and not counted.

### 9.3 What is measured

Per entry (`tunnels.csv`): position of the opening, its distance from the joint end and the side of the bone (sector, 2.9); equivalent diameter of the opening, of the throat, and the mean along the entry (from volume and length); length (geodesic depth of the last shell); volume; length divided by throat diameter; the straight distance reached and the straightness; the angle between the entry and the inward normal of the bone surface, and the angle to the long axis of the bone; the widening that ended it.

The centre-line of the main analysis inside the entry is reported as a second description that does not depend on the first: its length, the branches of `branches.csv` it belongs to, and the median pore diameter by local thickness (2.4).

Per bone and for the specimen (`tunnel_summary.csv`): number of joint tunnels and of joint windows; area of the outer surface in the joint region (from the surface mesh of the main analysis); tunnels, windows and both per area; the share of the joint surface they take (sum of the throat cross-sections per area); mean and median of diameter, length and volume. Four further columns give the number of tunnels if the joint region were 20 % shorter or longer, and if the length-to-width ratio that separates tunnels from windows were 25 % lower or higher. If a conclusion changes with these, it rests on the setting and not on the bone.

Also written: `tunnel_labels.tif` and `window_labels.tif` (and `blind_tunnel_labels.tif`, 9.7), label volumes on the grid of the analysed scan in which the voxels of every joint tunnel (window, blind tunnel) carry its number (where two entries share voxels, a voxel goes to the entry that reaches it first); `tunnel_centreline.csv`; `tunnels_3d.html`; `tunnel_report.html` with a section through every tunnel.

### 9.4 A study

`bonecanalnet tunnels <study folder>` (or `JOINT_TUNNELS = True` in `run_analysis.py`) does this for every specimen, collects one row per specimen and bone (`joint_tunnels/specimen_summary.csv`) and compares two conditions with the statistics of the main analysis (4.4): the specimen is the unit; permutation test on the difference of the means; Hedges' g; bootstrap interval; Benjamini–Hochberg correction over the tunnel descriptors of a bone; equivalence test and the four verdicts. A specimen without any tunnel has a count of 0 and no sizes; it enters the comparison of counts and drops out of the comparison of sizes.

Specimens are compared only if they have the same voxel size and tunnel settings; the study states it otherwise. The report of each condition, the comparison by position and the 3D map are described in 9.10.

### 9.5 Tunnels marked by hand

`--marked labels.tif` compares a label volume drawn by hand with the entries found in that specimen: for each marked label the share of its voxels that the main analysis has as pore space, as bone and as exterior; the entry that overlaps it most; the share of the marked volume inside that entry and of the entry inside the marked volume; the Dice coefficient. A marked blob and an entry are different objects (a blob drawn around a channel usually includes part of the marrow space behind it and part of the wall), so a Dice coefficient near 1 is not expected; the two shares say which of them is the larger one. The comparison belongs to the specimen: when the specimen is analysed again without the option, for instance by the study with other settings, it is repeated with the same volume.

The script `compare_tunnels.py` (section 8) makes the same comparison from outside the pipeline, with a report, sections and a 3D overlay of its own, against the whole network, the joint tunnels, or both.

### 9.6 Limits

- **The joint region is a distance, not anatomy.** It ends at a plane across the bone. The growth plate, where many small openings lie around the bone, is not recognised; the region length must be set so that it ends before it, and checked in the figure "Where the tunnels are".
- **Resolution.** A channel needs about three voxels across. At 5.45 µm this is 16 µm; at half resolution 33 µm, and half of the entries of a real knee were then too narrow to count. Counts from scans of different resolution cannot be compared.
- **The envelope decides what an opening is.** Openings wider than about twice `closing_radius` are not sealed by the envelope (2.2); they are outer surface, not tunnels. Large erosions are therefore not counted, and the surface from which a length is measured is the surface of the closing ball across the opening.
- **Length.** The geodesic distance on the voxel grid overestimates a straight length by up to about 5 %. A channel that crosses the wall obliquely is measured to where it starts to open on its shorter side.
- **The factors 2 and 4 and the ratio 1 are conventions.** They are stated with every result, the sensitivity of the count is reported, and they must be the same for all specimens of a study.
- **A scan of bone shows channels, not what is in them.** Whether a tunnel holds a vessel cannot be decided from the mineralised tissue.

### 9.7 Blind tunnels

An entry that ends in bone, with no second opening, is not a tunnel in the sense of 9.2. With `tunnel_include_blind: true` (the default) such entries are classified and the channels among them counted, in a class of their own.

- **Extent.** The entry of a blind channel is all of it: the pore space from the opening to where it ends.
- **Width.** The cross-section of a blind entry shrinks to nothing at its end, so its narrowest cross-section describes the tip, not the channel. Its width is the *median* over its depth of the equivalent diameter of the cross-section (`median_diameter`).
- **Length.** The number of geodesic shells from the opening to the end: the depth of the channel through the pore space.
- **Channel or pit.** A blind entry is a *blind tunnel* if its depth is at least `tunnel_min_aspect` (1) times the diameter of its *opening*, and a *pit* otherwise. The opening is used, not the median width, because a wide shallow depression of the surface with one thin deep corner has a small median width but a large opening.
- **Counted** are the blind tunnels in the joint region whose median diameter is at least `tunnel_min_diameter`: `blind_tunnel` in `tunnels.csv`, `n_blind_tunnels` in the summaries, `blind_tunnel_labels.tif`. Pits, blind entries below the resolution and those beyond the region are listed with the reason.
- **Never mixed.** `n_tunnels` keeps its meaning (entries that open into a wider pore space). `n_tunnels_all` is the sum of both kinds. The study tests both, and the count with a region 20 % shorter and longer and with a ratio 25 % lower and higher is reported for the blind tunnels as well.

Two limits are specific to blind tunnels. **"Ends in bone" means: at the resolution of the scan.** A channel that continues narrower than about three voxels looks blind; a blind tunnel of one scan may be a through tunnel of a sharper one. And a blind tunnel is measured about one voxel short (the opening patch covers the first layer), with the mouth, which includes the rim, slightly too wide: a blind channel whose true depth is about equal to its width may fall on either side of the ratio.

### 9.8 What the tunnel analysis needs: the mode `analysis: tunnels`

The tunnel analysis does not use the measurements of the whole pore network, but it is defined on the same objects. It needs, for each bone, (1) the bone and its name (2.1), (2) the tissue envelope that separates the pore space from the exterior (2.2), (3) the classified pore space, which decides what is pore network at all (2.3; this includes the local thickness), (4) the anatomical frame with the joint end (2.9) and (5) the outer surface with its joint distance. It does not need morphometry (2.8), the centre-line and the network (2.5 to 2.7), the regional maps (2.9), the pore network model, the statistics of the specimen, its figures or its report.

`analysis: tunnels` computes steps 1 to 5 exactly as the full analysis does (the same code), leaves out the rest and then runs the tunnel analysis. The tunnels, their measurements and their label volumes are identical in the two modes; the time per scan is about half. What is missing in this mode is what comes from the network: the centre-line inside the entries (`tunnel_centreline.csv`, `centreline_length`, `pore_diameter_local_thickness`) and the network in the 3D view. A study in this mode has no condition reports and no comparison of the whole pore network; it has the tunnel comparison.

A specimen that has a full analysis is used as it is by a tunnels-only study (nothing is computed again), and a tunnels-only run never overwrites a full analysis. A specimen analysed in tunnels mode is analysed in full when a full study asks for it.

### 9.9 The whole analysis on the joint tunnels only: `analysis: joint_tunnels`

In this mode everything the program does for the whole pore network (morphometry, centre-line and network, regional maps, specimen report, condition reports, comparison of conditions with all its statistics) is done with the joint tunnels as the only pore space.

1. Bone, envelope, classified pore space, frame and surface are computed as always.
2. The joint tunnels are found on this pore space with the method of this section, by the same function that the tunnel analysis uses afterwards on the saved labels.
3. **The labels are restricted.** Pore-network voxels inside the entry of a joint tunnel or of a blind tunnel (9.7, if they are counted) stay pore network. All other pore-network voxels become *macro void*, the class the program already has for the cavity a canal leads to (2.3). Closed pores are set aside. With `tunnel_network_windows: true` the windows are taken in as well; by default they are not, because a window does not travel through bone.
4. The local thickness is computed again for the entries alone. A sphere may reach out of an entry into the cavity or the exterior, as at any mouth, but no sphere centred in the cavity counts for a voxel of the entry; otherwise the wide space behind a tunnel would widen its inner end.
5. The analysis continues unchanged on these labels.

What the descriptors then mean:

| Descriptor | In this mode |
|---|---|
| pore volume, porosity, pore diameter (`Po.V`, `Po.Dm`, ...) | of the tunnel entries |
| centre-line, branches, nodes, total length | the centre-line of the entries; an entry is usually one branch, sometimes a few |
| openings on the outer surface (`N.mouths_periosteal`) | one per tunnel and per blind tunnel |
| openings on the cavity side (`N.mouths_endosteal`) | the inner ends of the tunnels; a tunnel that opens into the cavity at two places has two |
| paths through the wall (`N.transcortical_paths`) | connections from an outer opening to an inner end |
| macro void (`Ma.V`), endocortical surface | all other pore space of the bone and its surface: not the marrow cavity alone |
| regional profiles and maps | where the tunnel entries are, along and around the bone; outside the joint region they are empty |
| bone volume, bone thickness, tissue mineral measures | unchanged: the bone is the same |

Limits specific to this mode. The analysis inherits every convention of the tunnel definition (region length, end factor, ratio); a study must use the same ones for all scans. A specimen without a joint tunnel has an empty pore space: counts are zero, sizes are undefined, and such specimens are left out of the tests of sizes. Regional statistics are computed on few and small objects and have little power. The two analyses give tables with the same names and different content, so the program refuses to write one into the result folder of the other.

### 9.10 The tunnels of a study: conditions, positions, 3D map (`tunnelstudy.py`)

**Unit.** The specimen. Every number of a condition is a mean over its specimens, never over pooled tunnels: tunnels of one knee are not independent.

**Each condition.** For every descriptor of 9.3 and 9.7: the number of specimens that have a value, mean, standard deviation, smallest and largest value. A specimen without a tunnel has no tunnel width; it is left out of that mean and counted in the column of specimens with a value.

**Position.** The joint region of a bone is divided into four equal bands along the bone (distance from the joint end) and into the sectors around it that the regional maps of the main analysis use (2.9; eight by default). For every specimen the counted entries of a kind (tunnels, windows, blind tunnels) are counted in each cell. Three maps are formed: the bands alone, the sectors alone, and bands × sectors.

**Sides must be the same places.** A sector is "anterior" or "medial" only if the anatomical frame of the bone was found from its landmarks (2.9). If in any specimen it was not, the sectors of that bone are not compared; only the bands are.

**Test.** For each cell, the statistic is the difference between the two conditions in the mean number per specimen, divided by a scale that does not depend on the condition labels (the standard error from the spread of that cell over all specimens, plus a floor equal to the median of these standard errors, so that a cell with almost no spread cannot dominate). The condition labels of the specimens are permuted: all relabellings if there are at most 20,000, otherwise 10,000 random ones. `p` is the share of relabellings with a statistic at least as large in that cell; `p_fwe` the share in which the largest statistic over all cells of the map is at least as large (family-wise error over the cells of one map); `p_fwe_all` multiplies by the number of maps examined (bones × kinds × three maps), which is Bonferroni and conservative. A cell is reported as different only if `p_fwe_all` < 0.05; cells with `p_fwe` < 0.05 only are named as leads. Cells in which no specimen of either condition has an entry are not tested.

**What it can show.** With ten to twenty tunnels per knee a cell of the finest map holds a fraction of a tunnel on average, so only a strong and consistent difference can be significant. An empty result is not evidence that the tunnels are in the same places.

**3D map.** The joint regions are drawn on the bone surfaces of one specimen (of the reference condition, the one whose joint surface is closest to the median). Each cell is coloured by the difference in the mean number per specimen. Every opening of every specimen is placed on this surface at its distance from the joint end and its angle around the bone. This shows the side and height of an opening, not its exact place: bones differ in shape.

**Written** in `<study>/joint_tunnels/`: `tunnel_comparison.html`, `tunnel_difference_map_3d.html`, `tunnel_tests.csv`, `tunnel_position_tests.csv`, `specimen_summary.csv`, `all_tunnels.csv`, and for each condition `condition_<name>/tunnel_condition_report.html`, `tunnel_map_3d.html` and `tunnel_condition_summary.csv`.

## 10. References

- [Anderson MJ (2001). A new method for non-parametric multivariate analysis of variance. *Austral Ecology* 26:32–46.](https://onlinelibrary.wiley.com/doi/10.1111/j.1442-9993.2001.01070.pp.x)
- [Benjamini Y, Hochberg Y (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *J R Stat Soc B* 57:289–300.](https://academic.oup.com/jrsssb/article/57/1/289/7035855)
- [Bouxsein ML, Boyd SK, Christiansen BA, Guldberg RE, Jepsen KJ, Müller R (2010). Guidelines for assessment of bone microstructure in rodents using micro-computed tomography. *J Bone Miner Res* 25:1468–1486.](https://pubmed.ncbi.nlm.nih.gov/20533309/)
- [Buie HR, Campbell GM, Klinck RJ, MacNeil JA, Boyd SK (2007). Automatic segmentation of cortical and trabecular compartments based on a dual threshold technique for in vivo micro-CT bone analysis. *Bone* 41:505–515.](https://pubmed.ncbi.nlm.nih.gov/17693147/)
- [Cao T-T, Tang K, Mohamed A, Tan T-S (2010). Parallel banding algorithm to compute exact distance transform with the GPU. *Proc. ACM SIGGRAPH Symposium on Interactive 3D Graphics and Games*, 83–90.](https://scispace.com/pdf/parallel-banding-algorithm-to-compute-exact-distance-dgajwxpz3x.pdf)
- [Carballido-Gamio J, Bonaretti S, Kazakia GJ, Khosla S, Majumdar S, Lang TF, Burghardt AJ (2017). Statistical parametric mapping of HR-pQCT images: a tool for population-based local comparisons of micro-scale bone features. *Ann Biomed Eng* 45:949–962.](https://pubmed.ncbi.nlm.nih.gov/27830488/)
- [Cooper DML, Turinsky AL, Sensen CW, Hallgrímsson B (2003). Quantitative 3D analysis of the canal network in cortical bone by micro-computed tomography. *Anat Rec B* 274:169–179.](https://pubmed.ncbi.nlm.nih.gov/12964207/)
- [Dahl VA, Dahl AB (2023). Fast local thickness. *CVPR Workshops*.](https://orbit.dtu.dk/en/publications/fast-local-thickness/)
- [Dempster DW et al. (2013). Standardized nomenclature, symbols, and units for bone histomorphometry: a 2012 update. *J Bone Miner Res* 28:2–17.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3672237/)
- [Gostick JT (2017). Versatile and efficient pore network extraction method using marker-based watershed segmentation. *Phys Rev E* 96:023307.](https://pubmed.ncbi.nlm.nih.gov/28950550/)
- [Gostick JT et al. (2019). PoreSpy: a Python toolkit for quantitative analysis of porous media images. *J Open Source Softw* 4:1296.](https://joss.theoj.org/papers/10.21105/joss.01296)
- [Grüneboom A et al. (2019). A network of trans-cortical capillaries as mainstay for blood circulation in long bones. *Nat Metab* 1:236–250.](https://pubmed.ncbi.nlm.nih.gov/31620676/)
- [Hildebrand T, Rüegsegger P (1997). A new method for the model-independent assessment of thickness in three-dimensional images. *J Microsc* 185:67–75.](https://onlinelibrary.wiley.com/doi/abs/10.1046/j.1365-2818.1997.1340694.x)
- [Lakens D (2017). Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. *Soc Psychol Personal Sci* 8:355–362.](https://pubmed.ncbi.nlm.nih.gov/28736600/)
- [Lazic SE (2010). The problem of pseudoreplication in neuroscientific studies: is it affecting your analysis? *BMC Neurosci* 11:5.](https://pubmed.ncbi.nlm.nih.gov/20074371/)
- [Lee TC, Kashyap RL, Chu CN (1994). Building skeleton models via 3-D medial surface/axis thinning algorithms. *CVGIP Graph Models Image Process* 56:462–478.](https://www.sciencedirect.com/science/article/pii/S104996528471042X)
- [Legland D, Kiêu K, Devaux MF (2007). Computation of Minkowski measures on 2D and 3D binary images. *Image Anal Stereol* 26:83–92.](https://www.researchgate.net/publication/26469967_COMPUTATION_OF_MINKOWSKI_MEASURES_ON_2D_AND_3D_BINARY_IMAGES)
- [Nichols TE, Holmes AP (2002). Nonparametric permutation tests for functional neuroimaging: a primer with examples. *Hum Brain Mapp* 15:1–25.](https://pubmed.ncbi.nlm.nih.gov/11747097/)
- [Nunez-Iglesias J, Blanch AJ, Looker O, Dixon MW, Tilley L (2018). A new Python library to analyse skeleton images confirms malaria parasite remodelling of the red blood cell membrane skeleton. *PeerJ* 6:e4312.](https://pubmed.ncbi.nlm.nih.gov/29472997/)
- [Odgaard A, Gundersen HJG (1993). Quantification of connectivity in cancellous bone, with special emphasis on 3-D reconstructions. *Bone* 14:173–182.](https://pubmed.ncbi.nlm.nih.gov/8334036/)
- [Otsu N (1979). A threshold selection method from gray-level histograms. *IEEE Trans Syst Man Cybern* 9:62–66.](https://ieeexplore.ieee.org/document/4310076)
- [Pratt IV, Cooper DML (2017). A method for measuring the three-dimensional orientation of cortical canals with implications for comparative analysis of bone microstructure in vertebrates. *Micron* 92:32–38.](https://www.sciencedirect.com/science/article/pii/S0968432816301585)
- Romano J, Kromrey JD, Coraggio J, Skowronek J (2006). Appropriate statistics for ordinal level data: should we really be using t-test and Cohen's d for evaluating group differences on the NSSE and other surveys? *Annual meeting of the Florida Association of Institutional Research*.
- [Sato M, Bitter I, Bender MA, Kaufman AE, Nakajima M (2000). TEASAR: tree-structure extraction algorithm for accurate and robust skeletons. *Pacific Graphics*.](https://ieeexplore.ieee.org/document/883951)
- [Schneider P, Stauber M, Voide R, Stampanoni M, Donahue LR, Müller R (2007). Ultrastructural properties in cortical bone vary greatly in two inbred strains of mice as assessed by synchrotron light based micro- and nano-CT. *J Bone Miner Res* 22:1557–1570.](https://pubmed.ncbi.nlm.nih.gov/17605631/)
- [Waarsing JH, Day JS, Weinans H (2004). An improved segmentation method for in vivo µCT imaging. *J Bone Miner Res* 19:1640–1650.](https://pubmed.ncbi.nlm.nih.gov/15355559/)
- [Westfall PH, Young SS (1993). *Resampling-based multiple testing*. Wiley.](https://www.wiley-vch.de/de/fachgebiete/mathematik-und-statistik/resampling-based-multiple-testing-978-0-471-55761-6)
