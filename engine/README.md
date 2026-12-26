# Detection engine

These three files are unmodified copies from [CUDA-Accelerated T1w Brain Tumor Segmentation](https://github.com/Rushin-Mod/CUDA-Accelerated-T1w-Brain-Tumor-Segmentation), folder `code/src`, commit `daf4d7c8ed85cb44e9eccc860c5d9f41e39c2c5b` (26 Dec 2026).

| File | What it does |
|---|---|
| `preprocess_export.py` | Prepares a NIfTI scan: resampling, brightness correction, brain extraction |
| `align_canonical.py` | Fits the brain to the common grid |
| `detect_tumor_cuda_v5.cu` | Finds the tumor region on the GPU |

They are used under the MIT License. The original license is in [LICENSE](LICENSE) and must stay with these files.

## Build

```bat
nvcc -O3 -o detect_tumor_cuda_v5.exe detect_tumor_cuda_v5.cu
```

## Update

Make engine changes in the original repository first. Then copy the changed files here and update the commit above.
