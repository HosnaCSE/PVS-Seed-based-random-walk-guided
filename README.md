# Basal ganglia-guided PVS segmentation (seed-based random-walk guided)

Automatic segmentation of perivascular spaces (PVS) in the basal ganglia (BG) on infant T2-weighted MRI.

```
T2 + refined BG v1
  -> BG boundary, high-intensity correction (bright CSF removed from the rim, PVS notches filled)
  -> Frangi candidates inside the corrected BG
  -> RandomSeed: step 1 FP removal -> step 2 neighbourhood recovery -> step 3 boundary dot-like recovery
  -> S3: 15 explicit rules -> bright growth  =  final PVS
```

No fixed T2 values are used: brightness is always measured relative to each case's own BG tissue (quantiles, median, robust SD), and sizes are in mm / mm³. Ground truth is never used to make a prediction; it is only used for evaluation.

## Data: why this repository contains 2D slices only

The pipeline works on **full 3D MRI volumes**, and all results in the paper come from the 3D run. The images come from the **Baby Connectome Project (BCP)**. We have authorised access to use BCP for this research, but we are not allowed to redistribute the MRI. **No 3D MRI, 3D BG mask or 3D Frangi map is included in this repository.**

Instead, before publishing, we ran the 3D pipeline on the full volumes and exported, for each of the four example cases, **one 2D slice** (the slice shown in the paper figure) and the **3D result on that slice for every stage**. The public notebooks run the same methods on the 2D slice and show them **next to these prepared 3D results**, step by step.

| File in `input/Month/<case>/2d/` | Content |
|---|---|
| `T2_slice.nii.gz` | T2, figure slice |
| `T2_HSRM_Bg_Refine_V1_slice.nii.gz` | refined BG v1 (input BG), figure slice |
| `T2_Frangi_MeanStd_slice.nii.gz` | Frangi map (input), figure slice |
| `Ref3D_<stage>_slice.nii.gz` | **prepared 3D result** on this slice: BG corrected, Frangi, RandomSeed steps 1-3, S3 rules, S3 final |
| `T2_PvsGT_slice.nii.gz`, `T2_BgGT_slice.nii.gz` | manual GT on this slice (34-month case only; evaluation only) |
| `slice_info.json` | slice number, original volume size, voxel size, voxel counts of the 3D result |

Each slice is stored as an `X × 1 × Z` NIfTI with the original voxel size and world coordinates.

On one slice the methods do not see the neighbouring slices (3D neighbourhoods, 3D connected components), so the 2D run is close to, but not identical with, the 3D result:

| Case | Slice `[:, s, :]` | Final PVS on the slice, 3D result | Final PVS, 2D run | Dice 2D vs 3D |
|---|---|---|---|---|
| 3 months (`03mon`) | 164 | 27 | 23 | 0.920 |
| 6 months (`06mon`) | 159 | 40 | 31 | 0.873 |
| 24 months (`24mon`) | 147 | 43 | 40 | 0.964 |
| 34 months (`34mon`) | 136 | 69 | 59 | 0.906 |

The BG correction and the Frangi candidates are identical in 2D and 3D on all four slices. On the 34-month slice the final PVS reaches Dice 0.986 with the manual GT in 3D and 0.922 in the 2D run (3D volume Dice for this case: 0.922).

## Repository layout

```
pipeline_model.py        the 3D pipeline: all methods + batch run on full volumes (needs 3D MRI, not included)
pipeline_model_2d3d.py   2D public version: imports the methods from pipeline_model.py,
                         runs them on the 2D slice, compares with the prepared 3D result,
                         and (with 3D access) exports the 2d/ folders from the 3D run
sample_1.ipynb           3-month case,  step by step (2D run on top, prepared 3D result below) + BG crop
sample_2.ipynb           6-month case
sample_3.ipynb           24-month case
sample_4.ipynb           34-month case (with GT evaluation)
requirements.txt
input/Month/<case>/2d/   public 2D data (see above)
results/<case>/          created when you run the code
```

## Installation

Python ≥ 3.11 (tested on 3.13).

```bash
pip install -r requirements.txt
```

## Public use: 2D slices (works with this repository as it is)

From the repository root:

```bash
python pipeline_model_2d3d.py                       # all four cases
python pipeline_model_2d3d.py --cases 03mon 24mon   # selected cases
```

For each case this prints every stage (2D run, prepared 3D result, Dice between them) and writes to `results/<case>/`:

- `2Drun_*_slice.nii.gz`: masks of the 2D run
- `Slice_<s>_Final_FullSlice.png` (3D result) and `Slice_<s>_Final_FullSlice_2Drun.png`
- `Slice_<s>_BGcrop_T2.png`, `Slice_<s>_BGcrop_PVS.png`: BG-focused crop panels of the paper figure (3D result)
- `Slice_<s>_BGcrop_PVS_2Drun.png`: the same crop for the 2D run

To see every step, open `sample_1.ipynb` … `sample_4.ipynb` (saved with their outputs) or run them with Jupyter from the repository root.

## How it works with 3D MRI (BCP access or your own data)

`pipeline_model.py` is the 3D pipeline used for the paper. It needs, for each case, a folder `input/Month/<case>/` with:

| File | Content |
|---|---|
| `T2.nii.gz` | 3D T2-weighted MRI |
| `T2_HSRM_Bg_Refine_V1.nii.gz` | 3D refined BG mask (both hemispheres), same grid as the T2 |
| `T2_Frangi_MeanStd.nii.gz` | 3D Frangi map (optional: run with `--frangi compute` to compute it inside the BG) |
| `T2_PvsGT.nii.gz`, `T2_BgGT.nii.gz` | optional manual GT, evaluation only |

Then, from the repository root:

```bash
python pipeline_model.py                           # 3D run of the four cases in CASES
python pipeline_model.py --cases mycase            # your own case folder input/Month/mycase/
python pipeline_model.py --frangi compute          # compute Frangi instead of reading the file
python pipeline_model_2d3d.py --export-2d          # 3D run -> writes the public input/Month/<case>/2d/ folders
```

The 3D run writes the corrected BG, Frangi, RandomSeed and final PVS masks (full volume), the full-slice figure and the BG-crop panels to `results/<case>/`. For a case that is not in `CASES` the figure slice is chosen automatically (slice with the most final PVS) and the crop uses the default framing; add the case to `CASES` in `pipeline_model.py` to fix its slice and crop.

The axial slices are taken along the 2nd array dimension (`[:, s, :]`), as in our data; T2 and BG must be on the same voxel grid.

**Never commit 3D BCP files.** `.gitignore` excludes every `*.nii.gz` directly inside `input/Month/<case>/`, so only the `2d/` folders can be committed.

## BG-focused crop (paper figure)

The crop box is the BG of both hemispheres plus margins that are fractions of the case's BG size (`CROP_FRAC`, fixed on the 34-month case), plus a per-case adjustment in voxels. The slice and crop of each case are set in `CASES` in `pipeline_model.py`:

| Case | Slice | Crop (height × width, voxels) |
|---|---|---|
| 03mon | 164 | 95 × 90 |
| 06mon | 159 | 95 × 90 |
| 24mon | 147 | 95 × 90 |
| 34mon | 136 | 95 × 82 |

## Data availability

BCP data are available to qualified researchers through the Baby Connectome Project data access process. The 2D slices in this repository are provided only to demonstrate and reproduce the method.
