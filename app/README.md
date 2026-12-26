# HemiSight by The Medics (v0.9)

A desktop app for the classical CUDA T1w brain tumor pipeline. Four steps take you from a scan to a report.

![Review](docs/3_review.png)

| 1. Scan | 2. Detect | 4. Report |
|---|---|---|
| ![](docs/1_scan.png) | ![](docs/2_detect.png) | ![](docs/4_report.png) |

*Screenshots use the MNI152 template with a synthetic lesion and a stand-in for the GPU engine (tests/).*

## The four steps
1. **Scan**: drop a file, check the patient ID, start. Previous runs are listed here too.
2. **Detect**: stage status and timing, the engine output, Cancel and Run again. Review opens by itself when it finishes.
3. **Review**: axial, coronal and sagittal slices with a linked crosshair, the 3D view and the results. **Image** opens
   the view, colour, contrast, opacity, window and level controls.
4. **Report**: a preview of the three-page medical report. Patient name, age, referring doctor and scan date are optional. Save it as PDF, HTML or PNG. The tumor mask and JSON are here too.

Mouse on a slice: left-click moves the crosshair, the wheel changes slice, Ctrl+wheel zooms, middle-drag pans,
right-drag changes window and level, double-click fills the view.

The **confidence** score is a heuristic from image features. It is **not** a calibrated probability.

## Name and logo
The app name and team name are in `branding.py`. The logo parts are in `assets/`; the notes at the top of
`branding.py` say where each one is used.

## What it runs
| Input | Steps |
|---|---|
| `.nii` / `.nii.gz` | preprocess → align → CUDA engine → analysis |
| exported `.bin` (`exp_tumor_u16`) | align → CUDA engine → analysis |
| aligned `.bin` with a sibling `_mask.bin` | CUDA engine → analysis |

**Your project files are never modified:**
- `preprocess_export.py` and `align_canonical.py` are imported, not run as scripts, so `nyul_standard.json` is only read.
- The engine expects its input under `new_code_v5\...` relative to its working folder, so the GUI runs it inside
  `<run output folder>\engine_workspace`. It names the one scan `sub-<ID>_T1w.bin` there.
- The per-patient report logic from `visualize_results.py` is ported into `analysis.py`, because importing that
  script would create folders as a side effect.

Each run is saved to `<run output folder>\runs\<ID>_<timestamp>\`.

## Install (Windows)
Run `HemiSight-0.9-Setup.exe`. It includes Python, the engine, the scripts and the healthy-brain baseline, so there is
nothing to set up. Detection needs an NVIDIA GTX 16 series, RTX 20 series or newer card with driver 580 or newer. Without
one the app still opens saved runs. Results go to `%USERPROFILE%\HemiSight`.

## Run from source (Windows)
```bat
pip install -r app\requirements.txt
cd engine
nvcc -O3 -o detect_tumor_cuda_v5.exe detect_tumor_cuda_v5.cu
```
Then double-click `app\run_gui.bat`. Open **Settings** and fill in:
1. the `engine` folder (already filled in when you run from this repository)
2. `engine\detect_tumor_cuda_v5.exe`
3. the baseline folder: `new_code_v5\aligned_baseline_u16`. If you point it at `exp_baseline_u16` instead,
   the GUI aligns those volumes once and caches the result.
4. `dataset\patient_demographics.csv` (optional)
5. the run output folder (defaults to `%USERPROFILE%\TumorGUI_runs`)

**Patient ID:** the engine only reads `sub-RS*_T1w.bin`, so the ID must start with `RS`. It is filled in
from the file name automatically.

## Shortcuts
Ctrl+O opens a scan · Ctrl+R runs · T jumps to the tumor · H toggles the anomaly map · O toggles the tumor fill

## Files
`app.py` (window and steps), `branding.py`, `theme.py`, `widgets.py`, `slice_view.py`, `view3d.py`, `analysis.py`,
`report_export.py`, `pipeline.py`, `gpu.py` (graphics card check), `volume_io.py`. The `tests/` folder holds the synthetic data
makers and `fake_engine.py`, a CPU stand-in for testing without a GPU.

The license and the credits for reused code are in the repository's `LICENSE` and `THIRD_PARTY_NOTICES.md`.

Research prototype. Not a medical device.
