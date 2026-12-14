# PVS segmentation on GitHub Actions

This repository runs the supplied Frangi → RandomSeed → guided pipeline in **five separate GitHub Actions jobs**, with downloadable intermediate results. No local Python installation is needed. It uses the uploaded **already-refined HSRM BG mask** as the ROI; it does not retrain or rerun learned BG refinement.

## Upload and run in the browser

1. Create a **private** GitHub repository. Confirm you have permission to upload the MRI and ground truth to GitHub. Private repositories are still stored on GitHub servers.
2. Extract this ZIP. Upload **all contents of `PVS_GitHub_Actions/`**, including the hidden `.github/workflows/pvs.yml` folder, to the repository. GitHub's browser upload supports dragging folders/files. Keep the directory structure. Do not upload the outer ZIP alone.
3. Open **Actions → PVS segmentation (five stages) → Run workflow**. Select `reuse` (recommended for initial testing) or `compute` (full 3D Frangi, potentially very slow). Keep slice `147`. Click **Run workflow**.
4. Open the workflow run. The five jobs execute in order: **validate → frangi → randomseed → refine → visualize**. Each job has its own logs and uploaded artifact.
5. At the bottom of the completed workflow run, download `stage-5-slice-visualization` for the PNG, all 3D segmentation files, and `slice_metrics.json`. Other stage artifacts are also downloadable.

## Files

- `input/T2.nii.gz`: original T2 MRI
- `input/T2_HSRM_Bg_Refine_V1.nii.gz`: refined BG mask, used as final ROI
- `input/T2_Frangi_MeanStd.nii.gz`: optional existing Frangi mask, used when `frangi_mode=reuse`
- `input/T2_PvsGT.nii.gz`: optional GT for metrics and visual comparison only, never segmentation
- `scripts/segmentation_methods.py`: supplied segmentation methods and no-rotation visualization
- `scripts/stage.py`: runs one stage, reading prior results from Actions artifacts
- `.github/workflows/pvs.yml`: GitHub Actions workflow

## Output

`T2_HSRM_Bg_Refined_v1.nii.gz`, `T2_Frangi_MeanStd_v1.nii.gz`, `T2_RandomSeed_PVS_v1.nii.gz`, `T2_PVS_S3_v1.nii.gz`, `Slice_147_Upright_Comparison.png`, `slice_metrics.json`.

The visualization uses the native array `volume[:, 147, :]` with `origin="upper"`. It does **not** rotate, flip or transpose the MRI or masks.

**Important:** `reuse` reproduces the previously supplied Frangi-based pipeline; `compute` recalculates Frangi and may give different outputs if the original Frangi image was generated using different preprocessing or parameters. The current S3 rules were tuned on manually adjusted examples; do not treat GT Dice on this example as independent validation. The Actions runner may exhaust memory or time when computing Frangi over the full 3D volume. This project does not guarantee the compute mode will finish on a standard runner.

**Privacy:** The input MRI files are included in this ZIP because they were requested. Do not publish them in a public repository without appropriate authorization. `.gitignore` excludes generated results, but **does not exclude input data**, so the GitHub web uploader can include them. Delete input data from the repository when no longer needed.
