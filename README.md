<div align="center">

<img src="app/assets/logo.png" alt="HemiSight" width="240" />

# HemiSight

**Brain tumor detection and 3D analysis from T1-weighted MRI, by The Medics.**

![Platform](https://img.shields.io/badge/Platform-Windows%2010%20%7C%2011-0078D4)
![CUDA](https://img.shields.io/badge/CUDA-C%2B%2B-76B900?logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Qt](https://img.shields.io/badge/GUI-PySide6-41CD52?logo=qt&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-F5B83D)

HemiSight is a Windows desktop app that takes one T1-weighted (T1w) MRI scan,
finds and measures a suspected tumor region on the GPU, shows it in 2D and 3D,
and writes a medical-style report.

[Features](#features) · [Interface](#interface) · [Architecture](#system-architecture) · [Installation](#installation) · [Usage](#usage) · [Limitations](#limitations)

</div>

> **Research prototype. Not a medical device.** Do not use it for diagnosis or treatment decisions.

---

## Interface

![HemiSight review screen](app/docs/3_review.png)

| 1. Scan | 2. Detect | 4. Report |
|---|---|---|
| ![Scan step](app/docs/1_scan.png) | ![Detect step](app/docs/2_detect.png) | ![Report step](app/docs/4_report.png) |

*These pictures show a template brain with a made-up tumor, and a stand-in for the GPU engine. See the full [sample report (PDF)](app/docs/sample_report.pdf).*

## Features

### Detection
- **One scan at a time:** drop in a `.nii` or `.nii.gz` file and start. The app runs every stage for you.
- **CUDA engine:** compares the scan with healthy reference brains and with the mirrored side of the same brain.
- **No machine learning:** the method is classical image processing, with no training step and no model weights.
- **Live progress:** stage status, timing and engine output, with **Cancel** and **Run again**.

### Review
- **Linked slices:** axial, coronal and sagittal views that share one crosshair.
- **3D view:** the tumor inside the brain, with the current axial slice cutting through it.
- **Overlays:** tumor fill, outline, inner core and anomaly map, each with its own switch.
- **Measurements:** volume, share of the brain, maximum diameter, surface area, sphericity, inner core, hemisphere and lobes.
- **Confidence score:** a heuristic from image features. It is **not** a calibrated probability.

### Report
- **Three-page medical layout:** technique, findings, key images, impression and measurements.
- **Optional patient details:** name, age and sex, referring doctor and scan date.
- **Exports:** PDF, web page (HTML), page images (PNG), tumor mask (NIfTI) and data (JSON).

## System Architecture

```text
  [T1w MRI scan: .nii / .nii.gz]
           │
           ▼
  1. Preprocessing        ──► engine/preprocess_export.py
           │
           ▼
  2. Spatial Alignment    ──► engine/align_canonical.py
           │
           ▼
  3. CUDA Segmentation    ──► engine/detect_tumor_cuda_v5.cu
           │                  (uses the healthy reference scans)
           ▼
  4. Analysis             ──► app/analysis.py
           │
           ▼
  5. Review and Report    ──► app/app.py, app/report_export.py
```

| Stage | What it does |
| :--- | :--- |
| **1. Preprocessing** | Resamples to 1 mm voxels, corrects uneven brightness (N4), extracts the brain, centers it on its midline and standardizes intensity. |
| **2. Alignment** | Fits the brain to a common 192 × 224 × 192 grid and keeps its original physical volume. |
| **3. Segmentation** | Builds a healthy atlas from the reference scans, maps left-right differences and outlines the tumor region on the GPU. |
| **4. Analysis** | Measures the region and estimates which hemisphere and lobes it affects. |
| **5. Review and Report** | Shows the result in 2D and 3D and exports the report. |

The detection method comes from [CUDA-Accelerated T1w Brain Tumor Segmentation](https://github.com/Rushin-Mod/CUDA-Accelerated-T1w-Brain-Tumor-Segmentation). That repository has the research, the cohort results and the full history.

## Repository Layout

```text
.
├── app/                              # Desktop app
│   ├── app.py                        # Main window and the four steps
│   ├── pipeline.py                   # Runs the stages for one scan
│   ├── analysis.py                   # Measurements and per-scan report data
│   ├── report_export.py              # PDF, HTML, PNG, NIfTI and JSON export
│   ├── slice_view.py                 # Axial, coronal and sagittal views
│   ├── view3d.py                     # 3D view
│   ├── gpu.py                        # Graphics card and driver check
│   ├── run_gui.bat                   # Starts the app from source
│   ├── requirements.txt              # Python packages
│   ├── assets/                       # Logo and background
│   ├── docs/                         # Screenshots and sample report
│   └── tests/                        # Synthetic scans and a CPU stand-in engine
├── engine/                           # Detection engine
│   ├── preprocess_export.py          # Scan preparation
│   ├── align_canonical.py            # Alignment to the common grid
│   ├── detect_tumor_cuda_v5.cu       # CUDA segmentation engine (v5)
│   └── nyul_standard.json            # Shared brightness scale
├── website/                          # Demo website (static, no build step)
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

## Installation

### Requirements

| | Installer | From source |
|---|---|---|
| **System** | 64-bit Windows 10 or 11 | 64-bit Windows 10 or 11 |
| **Graphics card** | NVIDIA GTX 16 series, RTX 20 series or newer | NVIDIA card supported by your CUDA Toolkit |
| **Driver** | 580 or newer | One that matches your CUDA Toolkit |
| **Also needed** | Nothing | Python (3.12 is the version the installer uses), CUDA Toolkit, Visual Studio Build Tools with C++ |
| **Healthy reference scans** | Included | Not included, see step 4 below |

### Installer

Download [HemiSight-0.9-Setup.exe](https://github.com/Rushin-Mod/HemiSight/releases/download/v0.9/HemiSight-0.9-Setup.exe) from the [Releases](https://github.com/Rushin-Mod/HemiSight/releases) page and run it. It includes Python, the engine and the healthy reference scans, so there is nothing else to set up.

### Run from source

1. **Clone the repository:**
   ```bat
   git clone https://github.com/Rushin-Mod/HemiSight.git
   cd HemiSight
   ```

2. **Install the Python packages:**
   ```bat
   pip install -r app\requirements.txt
   ```

3. **Compile the CUDA engine** in the *x64 Native Tools Command Prompt for VS*:
   ```bat
   cd engine
   nvcc -O3 -o detect_tumor_cuda_v5.exe detect_tumor_cuda_v5.cu
   ```

4. **Add the healthy reference scans** to `engine\new_code_v5\aligned_baseline_u16`. The engine needs these preprocessed `.bin` files, and they are not in this repository.

5. **Start the app** by double-clicking `app\run_gui.bat`. Check the paths in **Settings** the first time.

The [app README](app/README.md) covers every setting and input type.

## Usage

1. **Scan:** drop a T1w scan and check the patient ID. It must start with `RS`, for example `RS012`.
2. **Detect:** wait for the stages to finish. Review opens by itself.
3. **Review:** look through the slices, the 3D view and the measurements.
4. **Report:** add patient details if you want them, then save the report.

| Control | Action |
|---|---|
| `Ctrl+O` | Open a scan |
| `Ctrl+R` | Run detection |
| `T` | Jump to the tumor |
| `H` | Show or hide the anomaly map |
| `O` | Show or hide the tumor fill |
| Left-click on a slice | Move the crosshair |
| Mouse wheel | Change slice |
| `Ctrl` + wheel | Zoom |
| Middle-drag | Pan |
| Right-drag | Change window and level |
| Double-click | Fill the view |

## Limitations

- **Research use only.** Every result needs review by a qualified radiologist.
- **One region, one scan type.** It outlines a single suspected tumor region from T1w scans. It does not assess edema, hemorrhage, midline shift or other findings.
- **The wrong side is possible.** The method relies on left-right symmetry, so a strong midline shift or scan artifacts can mislead it.
- **Small or faint tumors** are harder to measure accurately.
- **Lobes are estimates** based on position in the common grid.

## License

Released under the [MIT License](LICENSE). Reused work and its licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Author

**The Medics.** The team members are named in the [LICENSE](LICENSE).
