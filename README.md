# HemiSight

A Windows desktop app by The Medics that finds and measures brain tumors in T1-weighted MRI scans, shows them in 3D and writes a report.

![HemiSight review screen](app/docs/3_review.png)

*The picture shows a template brain with a made-up tumor, and a stand-in for the GPU engine.*

**Research prototype. Not a medical device. Do not use it for diagnosis or treatment decisions.**

## What is in here

| Folder | Contents |
|---|---|
| [`app/`](app) | The desktop app. Setup steps are in its README |
| [`engine/`](engine) | The CUDA detection engine and the scan preparation scripts |
| [`website/`](website) | The demo website, a static site with no build step |

## The method

The detection method comes from [CUDA-Accelerated T1w Brain Tumor Segmentation](https://github.com/Rushin-Mod/CUDA-Accelerated-T1w-Brain-Tumor-Segmentation). It compares a scan with healthy reference scans and with the mirrored side of the same brain. That repository has the research, the evaluation and the full history.

## Requirements

Windows, an NVIDIA graphics card, the CUDA Toolkit with Visual Studio Build Tools, and Python. The app also needs healthy reference scans, which are not in this repository.

## License

[MIT](LICENSE). Reused work and its licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
