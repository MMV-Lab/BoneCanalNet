# BoneCanalNet

<img src="./assets/bonecanalnet.png" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

Quantitative 3D analysis of the pore ("tunnel") system inside bones from micro-CT, for single specimens and for studies that compare conditions.

- **Input:** a raw CT reconstruction (grey values) or a binary bone segmentation, as a 3D TIFF, a folder of TIFF slices, or raw data with a Nikon `.xtekct` file. One bone or several per volume.
- **Per specimen:** the bone mask (if the input is a raw scan), about 140 descriptors of the pore system and the bone per bone, regional tables, 3D visualisations, figures and an HTML report.
- **Per study:** a report that characterises each condition, a report that compares two conditions with effect sizes, confidence intervals and permutation tests, and an interactive 3D map that shows where on the bones the conditions differ.
- **Joint tunnels:** a second, focused analysis of the channels that enter the bones through their surface at the joint, again per specimen, per condition and between conditions.

The pipeline builds on [PoreSpy](https://porespy.org) and [skan](https://skeleton-analysis.org), plus `edt`, `connected-components-3d`, scikit-image, numba, NetworkX, statsmodels, PyVista and Plotly.

[METHODS.md](./METHODS.md) explains every step with detail, for a brief full undertanding of the project you can start with our overview:

<details>
<summary><strong><span style="font-size:25px;">Overview</span></strong></summary>

<img src="./assets/1.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/2.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/3.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/4.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/5.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/6.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/7.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/8.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/9.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/10.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/11.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/12.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/13.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/14.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/15.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/16.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/17.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/18.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/19.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/20.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/21.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/22.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/23.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/24.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/25.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/26.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/27.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

<img src="./assets/28.PNG" style="max-width: 50%; height: auto; display: block; margin: 0 auto;"/>

</details>


<details>
<summary><strong><span style="font-size:25px;">Install</span></strong></summary>

Create a new [conda environment](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html#creating-an-environment-with-commands) or a [virtual environment](https://docs.python.org/3/library/venv.html) with **Python 3.10+**:

```bash
conda create -y -n BoneCanalNet -c conda-forge python=3.11
conda activate BoneCanalNet
```
Clone the repository:

```bash
git clone https://github.com/MMV-Lab/BoneCanalNet.git && cd BoneCanalNet

pip install -e .
# GPU support (pick the wheel matching your CUDA version; cuCIM is optional and exists for Linux only):
pip install cupy-cuda12x
```

Tests: `pip install pytest && pytest tests` (about 15 minutes).

</details>

<details>
<summary><strong><span style="font-size:25px;">Two scripts for everyday use</span></strong></summary>

| Script | What it does |
|---|---|
| `run_analysis.py` | a whole study from folders of scans: the whole pore network and the joint tunnels, for every specimen, every condition and the comparison |
| `compare_tunnels.py` | tunnels that somebody marked by hand in one scan, compared with what the analysis found in that specimen |

Everything they do is also available through the command-line tool `bonecanalnet`.

## A study: `run_analysis.py`

Put the scans of each condition in a folder of its own, then edit the block at the top of `run_analysis.py`:

```python
CONDITIONS = {"control": r"D:\scans\control", "CIA": r"D:\scans\CIA"}   # one folder of TIFF stacks per condition
REFERENCE  = "control"                      # the other condition is described relative to this one
CONFIG     = r"configs\murine_knee.yaml"    # settings of the analysis (one file for the whole study)
OUTPUT     = r"D:\knee_study_results"       # a local disk is much faster than a network share
SCRATCH    = None                           # fast local disk for temporary files (None: inside OUTPUT)
DEVICE     = "gpu"                          # "gpu" | "auto" (GPU if there is one) | "cpu"
GPUS       = "all"                          # or 0, or [0, 2, 3]: numbers as shown by nvidia-smi
JOBS       = "auto"                         # scans at the same time; "auto" = one per GPU
ONLY_FIRST = None                           # 1 = only the first scan of each condition, to check the settings
EQUIVALENCE_MARGIN = 10.0                   # percent: conditions count as "similar" if shown to differ by less
ANALYSIS      = "full"                      # what the analysis is run on (see below)
JOINT_TUNNELS = True                        # after it, the tunnels at the joint
```

and run `python run_analysis.py`. The names of the conditions are labels of your choice; they need not be the names of the folders. A folder that does not exist as seen from the machine that runs the script stops it at once with the path it looked for.

**What it does.**

1. Measures the noise level of all scans, so that every scan is filtered alike.
2. Analyses every scan in a process of its own (one per GPU): bone mask, bones, pore space, descriptors, network, regional tables, report.
3. Characterises each condition and compares the two conditions.
4. With `JOINT_TUNNELS = True`: finds the tunnels at the joint in every specimen from its saved results, then characterises each condition and compares the conditions for the tunnels. This step needs `tunnel_region_length` in the settings file and `save_labels: true` (both are set in `configs/murine_knee.yaml`).


**What it writes**, with the default settings (`ANALYSIS = "full"`, `JOINT_TUNNELS = True`):

| | Whole pore network | Tunnels at the joint |
|---|---|---|
| each specimen | `specimens/<name>/report.html`, `network_3d.html` | `specimens/<name>/joint_tunnels/tunnel_report.html`, `tunnels_3d.html` |
| each condition | `condition_<name>/condition_report.html`, `regional_map_3d.html` | `joint_tunnels/condition_<name>/tunnel_condition_report.html`, `tunnel_map_3d.html` |
| comparison | `comparison/comparison_report.html` | `joint_tunnels/tunnel_comparison.html` |
| 3D map of the comparison | `comparison/difference_map_3d.html` | `joint_tunnels/tunnel_difference_map_3d.html` |

**Starting, stopping, repeating.** Scans already analysed with the same settings are skipped, so the script can be interrupted and started again, and scans can be added later. The tunnel step is repeated only for specimens whose tunnel settings or program version changed. Start with `ONLY_FIRST = 1` (and, for a quick look at large scans, `downsample: 2` in the settings file), check the two specimen reports and their tunnel reports, then run everything at full resolution.

**`ANALYSIS`.** Each choice needs an `OUTPUT` folder of its own; the program refuses to write one analysis into the folder of another.

| Value | Meaning |
|---|---|
| `"full"` (default, recommended) | the whole pore network of every bone. With `JOINT_TUNNELS = True` the tunnels at the joint are analysed in addition, as a second set of reports |
| `"joint_tunnels"` | the same analysis and the same reports, but the pore space and the network are only the entries of the tunnels at the joint; all other pore space is treated as the cavity the tunnels lead to (`METHODS.md`, 9.9) |
| `"tunnels"` | no network analysis: only the tables, label volumes and reports of the tunnels, in about half the time per scan (`METHODS.md`, 9.8) |

The whole network gives the context that the tunnels need (is a difference local to the joint surface, or part of a general change?), and the tunnel analysis measures the tunnels directly; `"full"` with `JOINT_TUNNELS = True` gives both from one run.

</details>


<details>
<summary><strong><span style="font-size:25px;">Running without the script</span></strong></summary>

```bash
bonecanalnet gpu-check                 # once per machine: every GPU, a few minutes
python run_analysis.py                 # DEVICE = "gpu", GPUS = "all", JOBS = "auto"
# or
bonecanalnet study manifest.csv -o study/ -c configs/murine_knee.yaml --group condition --device gpu --gpus all --jobs 4
```

`bonecanalnet gpu-check` tests every GPU of the machine: do its results equal those of the CPU, and how long does each operation take? Run it once before the first study on a machine.

**What runs on the GPU.** Distance transforms, the morphology built on them (closing, opening, erosion, dilation), distance maps and local thickness. Loading, thresholding, connected components, thinning, the network analysis, the statistics and the joint tunnels run on the CPU, so the processor cores stay busy during a GPU run.

**One GPU.** `JOBS = "auto"` analyses one scan at a time. At the end the console lists, for every scan, the share of the distance and thickness computations that ran on the GPU. The rest are operations that are not cut into tiles: those whose reach exceeds a quarter of the tile side, and undivided coarse arrays that are longer than 1024 voxels or larger than the free memory. The log names the reason for each.

**Several GPUs.** `GPUS = "all"` and `JOBS = "auto"` start one worker per GPU. Each worker sees only its GPU. Each scan needs host memory of its own (about 8 times the size of its TIFF file) and the workers share the processor cores, so on a server the number of scans at a time is limited by memory and cores as much as by GPUs. `JOBS` may exceed the number of GPUs; the workers then share them.

**If something goes wrong.** `DEVICE = "gpu"` stops at the start if no GPU can be used and says why. If the GPU session is lost during a scan, that scan finishes on the CPU, the next scan starts with a new session, and the summary says so. `DEVICE = "auto"` uses the CPU when there is no GPU. `DEVICE = "cpu"` never touches the GPU.

Settings in the YAML file: `device`, `gpu_id` (single runs), `gpu_tile`, `gpu_memory_fraction`, `gpu_wait`. A script of your own that calls `run_study` must put the call under `if __name__ == "__main__":`, as `run_analysis.py` does, because the worker processes import the script.

## The same study with the command-line tool

**1. List the scans** in a CSV file, one row per specimen. The column with the condition can have any name.

```csv
specimen,volume,condition
K01,scans/K01.tif,condition 1
K02,scans/K02.tif,condition 1
K07,scans/K07.tif,condition 2
```

`volume` is a 3D TIFF, a folder of TIFF slices, or a `.vol`/`.raw` file with its `.xtekct` file beside it (the voxel size is then read from it).

**2. Write one configuration file for the study.** `configs/murine_knee.yaml` holds the settings for murine knee scans with 5.45 µm voxels, including the joint tunnels; `configs/knee_study.yaml` is a starting point for knee scans with 0.05 mm voxels; `configs/default.yaml` lists every setting. The essential lines:

```yaml
voxel_size: 0.04999729
unit: mm
anatomy: knee            # recognise femur, tibia, fibula, patella; analyse femur and tibia
n_bones: auto
closing_radius: 0.75     # mm; must exceed the radius of the widest opening of the pore system
region_axial_step: 1.0   # mm; thickness of the slices along the bone, counted from the joint
region_shell_depth: 1.0  # mm; "outer zone" = within this depth of the bone surface
```

**3. Run.**

```bash
bonecanalnet study manifest.csv -o study -c study.yaml --group condition
bonecanalnet tunnels study -c study.yaml --group condition --reference "condition 1"     # the joint tunnels, afterwards
```

Finished specimens are not repeated when the command is run again (for example after adding scans), unless a setting changed.

**4. Check every specimen before reading the statistics.** Open `study/specimens/<name>/report.html`:

- section 2a: does the orange outline follow the bone, thin trabeculae included, and nothing else?
- section 2: are femur and tibia named correctly, and is the pore space (blue) what you expect, also at the cut ends?
- the warnings at the top.

**5. Read the reports.**

```
study/
  condition_<name>/condition_report.html     what characterises this condition
  condition_<name>/regional_map_3d.html      regional means on the bones, interactive
  comparison/comparison_report.html          differences and similarities between the conditions
  comparison/difference_map_3d.html          where on the bones the conditions differ, interactive
  comparison/*.csv                           every table behind the report
  joint_tunnels/                             the tunnels at the joint: conditions and comparison (below)
  specimens/<name>/                          full output of each specimen (below)
  manifest_analysed.csv, config_used.yaml
```

Each report starts with the findings in plain sentences, followed by cautions that apply to this data set (sample size, segmentation, bone names), the figures, and the tables. To repeat only the statistics, for example with another reference condition or equivalence margin:

```bash
bonecanalnet describe study/manifest_analysed.csv -o study --group condition
bonecanalnet compare  study/manifest_analysed.csv -o study/comparison --group condition --reference "condition 1" --equivalence 10
```


## Other commands

```bash
# one volume (raw CT or segmentation)
bonecanalnet run scan.tif -o results/K01 -c study.yaml

# only the bone segmentation of a raw scan, with the check figure
bonecanalnet segment scan.tif -o seg/K01

# a single bone, given as a segmentation
bonecanalnet run femur_mask.tif -o results/F01 --set n_bones=1 --set "bone_names=[femur]"

# compare a run with a reference segmentation of the pores, if one exists (METHODS.md, section 5)
bonecanalnet evaluate results/Bone1 pores.tiff

# write the 3D scene and the VTK files of analysed specimens again (one specimen or a whole study); nothing is computed anew
bonecanalnet view study

# write docs/METHODS.html and docs/README.html again, after editing METHODS.md or README.md
bonecanalnet docs
```

From Python:

```python
from bonecanalnet.config import Config
from bonecanalnet.study import run_study

if __name__ == "__main__":
    run_study("manifest.csv", "study", Config.from_yaml("study.yaml"), group="condition")
```
</details>

<details>
<summary><strong><span style="font-size:25px;">Reading the comparison report</span></strong></summary>

Every descriptor of a bone gets one of four verdicts, after correction for the number of descriptors:

| Verdict | Meaning |
|---|---|
| different | the conditions differ |
| different, but within the margin | they differ, and the difference is smaller than the equivalence margin (default ±10 %): statistically clear, but small |
| similar | shown to be equal within the margin |
| inconclusive | neither was shown; the data are compatible with a difference and with none |

Local differences (slices and regions of a bone) come in two grades. **Firm**: significant after correction over the whole regional analysis, that is all regions, descriptors, bones and ways of dividing the bone. **Needing confirmation**: significant among the regions of their own map only; the report says how many of these are expected by chance. Treat the second grade as leads for a follow-up, not as results.


### How many specimens?

The tests compare specimens, not pores. With three specimens per condition no permutation test can give p below 0.1; with five the minimum is 0.008, and after correction for many descriptors or regions only large, consistent differences are significant. The reports state these limits for the data at hand. Effect sizes and confidence intervals are given for every comparison and remain meaningful with few specimens.

## Joint tunnels

The main analysis describes the whole pore network of each bone. This additional analysis answers a narrower question: where does the pore system open onto the bone surface *at the joint*, and what do these entries look like? Only the entry counts: the channel from the surface through the bone wall up to where it opens into the wider pore space behind it.

```bash
# after a full study (run_analysis.py does this at the end when JOINT_TUNNELS = True)
bonecanalnet tunnels D:\knee_study_results -c configs\murine_knee.yaml --group condition --reference control

# one specimen, compared with tunnels that somebody marked by hand
bonecanalnet tunnels D:\knee_study_results\specimens\K01 -c configs\murine_knee.yaml --marked tunnel_segmentation.tif

# the whole analysis and all reports on the joint tunnels only (ANALYSIS = "joint_tunnels" in run_analysis.py); a folder of its own
bonecanalnet study manifest.csv -o D:\knee_joint_tunnels -c configs\murine_knee.yaml --analysis joint_tunnels --reference control

# only the tunnels, from the scans, without the analysis of the whole network (ANALYSIS = "tunnels" in run_analysis.py)
bonecanalnet study manifest.csv -o D:\knee_tunnels -c configs\murine_knee.yaml --analysis tunnels --reference control
```

It needs the results of the main analysis with `save_labels: true` (the default) and one decision, `tunnel_region_length` in the settings file: up to which distance from its joint end the surface of a bone counts as joint, one value per bone.

| Term | Meaning |
|---|---|
| joint region | the surface of a bone within `tunnel_region_length` of its joint end, measured along the bone |
| entry | from an opening on the surface, the pore space is followed inward and its width measured at every depth; the entry ends where the cross-section exceeds twice the narrowest one, provided it goes on to four times (the channel has opened into a marrow space) |
| tunnel | an entry that opens into a wider space and is at least as long as it is wide at its narrowest point |
| window | the same, but shorter than wide: a hole in a thin wall |
| blind tunnel | an entry that ends in bone and is at least as deep as its opening is wide; counted separately from the tunnels (`tunnel_include_blind`) |
| pit | an entry that ends in bone and is shallower than its opening is wide: listed, not counted |
| not counted | pits, entries that never widen or lead back to the surface, those narrower than three voxels, and those beyond the joint region; all are listed with the reason |

Written for every specimen, in `specimens/<name>/joint_tunnels/`:

```
tunnel_report.html      findings, where the tunnels are, a section through every tunnel, how each entry was delimited
tunnels_3d.html         the entries as solids over the whole pore network; openings numbered as in the table
tunnels.csv             one row per opening: kind, position, diameters, length, volume, direction, centre-line inside
tunnel_labels.tif       the entries of the joint tunnels as a label volume on the grid of the analysed scan (value = tunnel number)
window_labels.tif       the same for the windows
blind_tunnel_labels.tif the same for the blind tunnels
tunnel_centreline.csv   the centre-line of the pore network inside the tunnel entries (not in the mode analysis: tunnels)
tunnel_summary.csv      per bone: counts, tunnels per mm2 of joint surface, sizes, and how the count changes with the settings
marked_tunnels.csv      with --marked: every marked tunnel against the entry that was found there
                        (kept when the specimen is analysed again, e.g. by the study, as long as the marked volume is still there)
```

and for the study, in `joint_tunnels/`:

```
tunnel_comparison.html            the two conditions compared: descriptors, where the tunnels are, links to everything else
tunnel_difference_map_3d.html     the joint region in 3D, coloured by the difference in tunnels per specimen
condition_<name>/tunnel_condition_report.html, tunnel_map_3d.html, tunnel_condition_summary.csv     one condition
specimen_summary.csv              one row per specimen and bone
all_tunnels.csv                   every opening of every specimen
tunnel_tests.csv                  tests of the descriptors (count, density, width, length, ...)
tunnel_position_tests.csv         tests by position: bands along the bone, sectors around it, both
```
</details>

<details>
<summary><strong><span style="font-size:25px;">Tunnels marked by hand: Compare Tunnels Details</span></strong></summary>

## Tunnels marked by hand: `compare_tunnels.py`

```bash
python compare_tunnels.py "tunnel_segmentation.tif" Results/study/specimens/K01 --mode both -o Results/tunnel_check_K01
```

Put a path in quotes if it contains spaces.

| `--mode` | Compared with | Written to |
|---|---|---|
| `network` (default) | the whole pore network of the analysis: is the marked volume pore space, and does a centre-line run along it? | the output folder |
| `tunnel` | the joint tunnels only: is the marked tunnel one of the tunnel entries that the analysis counts at the joint, and how well do the two volumes overlap? Needs the tunnel analysis of the specimen (`joint_tunnels/`) | `<output>/tunnel/` |
| `both` | both; `<output>/report.html` puts the two verdicts side by side | `<output>/network/` and `<output>/tunnel/` |

The output folder defaults to `<specimen folder>/tunnel_check`. Each comparison writes:

```
report.html               START HERE: the verdict for every marked tunnel with its reason, the numbers, the figures and the link to the 3D view
tunnel_overlay_3d.html    the marked tunnels over the pore network (or over the tunnel entries) of the analysis; buttons go to each tunnel
tunnel_<n>_sections.png   three sections through each marked tunnel: bone and pore of the analysis, the outline of the marked tunnel, the centre-line
tunnel_positions.png      where the marked tunnels lie in the bones
tunnel_summary.csv        the numbers of the report, and more, one row per marked tunnel
```

Other options: `--windows` (tunnel mode: count the windows among the tunnel entries), `--tolerance` (how close a centre-line point must be to count as inside a marked tunnel, in analysed voxels), `--margin` (how far around the tunnels the 3D view is drawn in detail), `--no-context` and `--network-points` (a smaller 3D file). `python compare_tunnels.py -h` lists them.

Inside the pipeline, `bonecanalnet tunnels <specimen> --marked labels.tif` adds the same comparison with the tunnel entries to the tunnel report of that specimen.

</details>



<details>
<summary><strong><span style="font-size:25px;">Outputs per specimen</span></strong></summary>

```
specimens/K01/
  report.html                 summary, warnings, segmentation check, QC, figures, statistics
  summary.csv                 one row per bone + "all"
  segmentation/bone_mask.tif  bone mask derived from the raw scan
  network_3d.html             interactive scene of the pore network: the whole centre-line (branches and the links inside junctions)
  tables/
    regions.csv               regional sums (distance from joint x sector x depth zone)
    branches.csv, nodes.csv   skeleton graph (large)
    profiles.csv, distributions.csv, pore_components.csv, mouths.csv, snow_*.csv, stats_*.csv
  figures/*.png               segmentation check, QC sections, distributions, orientation, profiles, network, renders
  labels/<bone>_compartments.tif   0 exterior, 1 bone, 2 macro void, 3 pore network, 4 closed pores, 5 excluded, 6 other bone
  network/<bone>_surface_regions.npz   bone surface with anatomical coordinates (canvas of the 3D maps)
  joint_tunnels/              the tunnels at the joint of this specimen (see "Joint tunnels")
  vtk/, run.json, run.log
```

</details>


<details>
<summary><strong><span style="font-size:25px;">Settings to decide before run a study</span></strong></summary>


| Setting | What to check | How to set it |
|---|---|---|
| `voxel_size`, `unit` | Without them all results are in voxels. Read automatically from an `.xtekct` file. | Scan metadata. |
| `threshold`, `threshold_method` | The outline in section 2a of the specimen reports. | `auto` computes it per scan. A number fixes the grey value for all scans (only if the grey scale is calibrated and constant). |
| `denoise_sigma` | Speckle in the mask (filter too weak) or lost trabeculae (too strong). | `auto`; a study uses one value for all scans. |
| `anatomy`, `bones` | The figure "Bones found in the scan" in every specimen report. | `knee`, or `generic` with `n_bones` and `bone_names`. |
| `femur_towards` | Whether all knees are mounted the same way in the scanner. | `auto` names femur and tibia from fibula and patella. `+z` (femur towards the last slices), `-z`, `+y` ... fixes the names and reports specimens whose landmarks disagree. |
| `snow_downsample` | The pore-body network (SNOW2) depends on its grid; all bones of a study must use the same. | One number: 2 is a good compromise for 5 µm scans; 1 = full resolution (about 60 bytes of memory per voxel of the box around the pore space: 25 to 45 GB and 10 to 20 minutes or more per bone of a scan of this size). Not `auto` in a study. |
| `repair_slices` | The specimen report says "Slices replaced" if a placeholder image was found in the stack. | `auto`. Check the original images of a scan that needed it. |
| `downsample` | Fine-structure descriptors and tunnel counts change with resolution. | 1 for the study; 2 only for a quick check of the settings. The same for all specimens. |
| `closing_radius` | Leak warnings; pore space at the surface in the QC figures. | Larger than the radius of the widest opening of the pore system (150 µm in `configs/murine_knee.yaml`). |
| `region_axial_step`, `region_shell_depth`, `n_sectors` | Thick slices and few sectors give fewer, more reliable regions. | Physical units. |
| `macro_threshold` | `none` analyses the whole internal pore space. | A number only for studies of cortical canals. |
| `save_labels` | The joint tunnels and `compare_tunnels.py` read the label volumes of each specimen. | `true`. |
| `tunnel_region_length` | Joint tunnels: the figure "Where the tunnels are" of a tunnel report; the joint region should end before the growth plate. | One length per bone, e.g. `{femur: 1200, tibia: 600}` (µm). Has no default. |
| `tunnel_include_blind` | Whether channels that end in bone are counted (separately) as blind tunnels. | `true` (default). |
| `analysis` | What the analysis is run on. `run_analysis.py` sets it from `ANALYSIS`. | `full`. |

Numbers are in the unit of `voxel_size`; strings ending in `vox` are in voxels. Use physical units and one file for a study. The study commands stop or warn if specimens were analysed with different settings.

</details>


<details>
<summary><strong><span style="font-size:25px;">Limitations and considerations</span></strong></summary>

- Check the first specimens of every study (segmentation outline, bone names, pore space, joint region) before trusting its statistics; settings usually need adjusting to a new kind of scan.
- Descriptors of fine structure depend on resolution, noise and filtering. Compare only scans made and processed in the same way.
- One threshold per scan cannot separate "thinner bone" from "less mineralised bone". The comparison report tests whether the bone grey value differs between conditions.
- Regions are defined by distance from the joint. Bones of different size are not compared at the same anatomical sites.
- Regional maps need specimens: with five or six per condition only strong local differences survive correction.
- The statistics assume independent animals and conditions that were scanned and reconstructed alike. Findings marked as needing confirmation are leads, not results; a finding of an exploratory study should be confirmed in an independent set of animals.
- The pore space of trabecular bone is a foam, not a set of tubes. Counts of branches and junctions depend on the skeleton cleaning rules; counts of openings and of small unconnected components depend on the envelope.
- Pores and trabeculae narrower than about three voxels are below the resolution of the analysis.
- Joint tunnels: the joint region is a distance from the joint end, not an anatomical boundary, and the count of tunnels depends on where it ends; openings wider than about twice `closing_radius` count as outer surface, so large erosions are not tunnels; a tunnel that "ends in bone" does so at the resolution of the scan; whether a channel holds a vessel cannot be seen in a scan of bone.

</details>
