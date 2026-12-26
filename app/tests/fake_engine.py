"""Stand-in for detect_tumor_cuda_v5 (no GPU here): same folder layout and output files.

Segments the brightest connected blob inside the brain mask. ONLY for testing the GUI plumbing.
"""
import glob
import os
import struct
import sys
import numpy as np
from scipy import ndimage as ndi

DZ, DY, DX = 192, 224, 192


def xx_side(m):
    """Keep the hemisphere whose asymmetry is darker-vs-mirror? Here: both; caller picks largest blob."""
    return m
v5 = "new_code_v5"
base = [p for p in glob.glob(os.path.join(v5, "aligned_baseline_u16", "*.bin")) if not p.endswith("_mask.bin")]
tum = [p for p in sorted(glob.glob(os.path.join(v5, "aligned_tumor_u16", "sub-RS*_T1w.bin"))) if not p.endswith("_mask.bin")]
if not base or not tum:
    print("Error: Missing aligned baseline or tumor .bin files.", file=sys.stderr)
    sys.exit(1)
out_dir = os.path.join(v5, "cuda_segmented_out")
os.makedirs(out_dir, exist_ok=True)
fc = open(os.path.join(out_dir, "segmentation_summary_v5.csv"), "w")
fc.write("index,rs_number,stem,seed_z,seed_y,seed_x,centroid_z,centroid_y,centroid_x,pred_hemi,observed_volume_ml\n")
inner = None
atlas = np.zeros((DZ, DY, DX), np.float32)
for p in base:
    with open(p, "rb") as f:
        f.read(18)
        atlas += np.frombuffer(f.read(), "<u2").reshape(DZ, DY, DX)
atlas = ndi.gaussian_filter(atlas / len(base), 1.5)
for i, p in enumerate(tum, 1):
    with open(p, "rb") as f:
        hdr = f.read(18)
        vol = np.frombuffer(f.read(), "<u2").reshape(DZ, DY, DX)
    m = np.fromfile(p[:-4] + "_mask.bin", np.uint8).reshape(DZ, DY, DX) > 0
    if inner is None:
        inner = ndi.binary_erosion(m, iterations=4)
    # anomaly vs the mean healthy baseline (the real engine uses a z-score atlas + asymmetry)
    v = ndi.gaussian_filter(vol.astype(np.float32), 1.5)
    dev = np.abs(v - atlas) * m
    thr = max(np.percentile(dev[m], 98.0), 3000)
    cand = ndi.binary_opening(dev > thr, iterations=2)
    lab, n = ndi.label(cand)
    seg = np.zeros_like(m)
    if n:
        sizes = ndi.sum(cand, lab, range(1, n + 1))
        seg = lab == 1 + int(np.argmax(sizes))
        seg = ndi.binary_closing(seg, iterations=3)
        for ax in range(3):                       # per-slice hole filling (lesion touches the cortex)
            for k in range(seg.shape[ax]):
                idx = [slice(None)] * 3
                idx[ax] = k
                seg[tuple(idx)] = ndi.binary_fill_holes(seg[tuple(idx)])
        seg &= m
    out = np.where(seg, vol, 0).astype("<u2")
    with open(os.path.join(out_dir, "subtracted_tumor_test_%d.bin" % i), "wb") as f:
        f.write(hdr)
        f.write(out.tobytes())
    vz, vy, vx = struct.unpack("<3H3f", hdr)[3:]
    zz, yy, xx = np.nonzero(seg)
    k = int(np.argmax(vol[seg])) if zz.size else 0
    stem = os.path.basename(p)[:-4]
    pid = stem[4:stem.find("_")]
    side = "L" if zz.size and xx.mean() < 95.5 else "R"
    ml = seg.sum() * vz * vy * vx / 1000
    fc.write("%d,%s,%s,%d,%d,%d,%.2f,%.2f,%.2f,%s,%.2f\n" % (i, pid, stem, zz[k], yy[k], xx[k], zz.mean(), yy.mean(), xx.mean(), side, ml))
    print("%s | observed %.2f mL | accuracy: N/A" % (pid, ml))
inner.astype(np.uint8).tofile(os.path.join(v5, "canonical_inner_mask.bin"))
