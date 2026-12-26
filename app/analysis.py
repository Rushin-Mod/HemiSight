"""Per-scan analysis and report, ported from the project's visualize_results.py.

visualize_results.py is not imported directly because it creates folders under
code/src/new_code_v5 at import time and loops over the whole cohort. The functions
below are copied from it (marked "from visualize_results") and parameterised for one run.
"""
import csv
import glob
import json
import os
import re

import numpy as np
from scipy import ndimage as ndi

import volume_io as vio

LOBES = ["frontal", "temporal", "parietal", "occipital", "insula", "deep", "peritrigonal"]
SPATIAL_TOL_MM = 45.0
OVERLAP_TOL = 0.15
VOL_REL_TOL_PCT = 35.0


# ----------------------------------------------------------------------------
# from visualize_results
# ----------------------------------------------------------------------------
def load_demo(csv_path):
    demo = {}
    if not csv_path or not os.path.isfile(csv_path):
        return demo
    with open(csv_path, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 8:
                continue
            m = re.search(r"RS\s*(\d+)", row[0], re.IGNORECASE)
            if not m:
                continue
            pid = "RS%03d" % int(m.group(1))
            loc = row[5].lower()
            vols = [float(x) for x in re.findall(r"[0-9]+(?:\.[0-9]+)?", row[6])]
            hemi = set()
            if "left" in loc:
                hemi.add("L")
            if "right" in loc or "rght" in loc:
                hemi.add("R")
            if "bilateral" in loc or not hemi:
                hemi = {"L", "R"}
            lobes = set()
            for k, keys in {
                "frontal": ["frontal"],
                "temporal": ["temporal", "sylvian", "slyvian"],
                "parietal": ["parietal", "splenium"],
                "occipital": ["occipital"],
                "insula": ["insula", "insular"],
                "deep": ["basal ganglia", "thalamus"],
                "peritrigonal": ["trigonal"],
            }.items():
                if any(s in loc for s in keys):
                    lobes.add(k)
            demo[pid] = dict(loc=row[5].strip(), sz_str=row[6].strip(), gt=sum(vols) if vols else 0.0,
                             hemi=hemi, lobes=lobes or set(LOBES), patho=row[7].strip())
    return demo


def lobe_masks(brain):
    """Anatomical lobe regions in canonical coordinates (z inf->sup, y post->ant, x L->R)."""
    zz, yy, xx = np.nonzero(brain)
    z0, z1, y0, y1, x0, x1 = zz.min(), zz.max(), yy.min(), yy.max(), xx.min(), xx.max()
    fz = (np.arange(brain.shape[0])[:, None, None] - z0) / max(z1 - z0, 1)
    fy = (np.arange(brain.shape[1])[None, :, None] - y0) / max(y1 - y0, 1)
    fx = (np.arange(brain.shape[2])[None, None, :] - x0) / max(x1 - x0, 1)
    lat = np.abs(fx - 0.5)
    M = {
        "frontal":      (fy > 0.42) & (fz > 0.16),
        "temporal":     (fy > 0.18) & (fy < 0.72) & (fz < 0.68) & (lat > 0.06),
        "parietal":     (fy > 0.12) & (fy < 0.65) & (fz > 0.38),
        "occipital":    (fy < 0.35),
        "insula":       (fy > 0.35) & (fy < 0.72) & (fz > 0.20) & (fz < 0.68) & (lat > 0.10) & (lat < 0.38),
        "deep":         (fy > 0.30) & (fy < 0.70) & (fz > 0.20) & (fz < 0.68) & (lat < 0.28),
        "peritrigonal": (fy > 0.15) & (fy < 0.58) & (fz > 0.25) & (fz < 0.72) & (lat > 0.05) & (lat < 0.38),
    }
    left = np.broadcast_to(fx < 0.5, brain.shape)
    return {k: np.broadcast_to(v, brain.shape) & brain for k, v in M.items()}, left


def target_region_mask(d, lm, left, brain):
    region = np.zeros_like(brain, dtype=bool)
    for lb in d["lobes"]:
        region |= lm[lb]
    hm = np.zeros_like(brain, dtype=bool)
    if "L" in d["hemi"]:
        hm |= left
    if "R" in d["hemi"]:
        hm |= ~left
    return region & hm & brain


def window_t1w(vol_slice, p_lo, p_hi):
    norm = np.clip((vol_slice - p_lo) / max(p_hi - p_lo, 1.0), 0.0, 1.0)
    out = np.power(norm, 0.92)
    out[vol_slice <= 0] = 0.0
    return out


def compute_inner_core_mask(vol, mask):
    """Higher-severity inner region inside the segmented lesion."""
    core = np.zeros_like(mask, dtype=bool)
    zz, yy, xx = np.nonzero(mask)
    if zz.size == 0:
        return core
    z0, z1 = max(0, int(zz.min()) - 2), min(mask.shape[0], int(zz.max()) + 3)
    y0, y1 = max(0, int(yy.min()) - 2), min(mask.shape[1], int(yy.max()) + 3)
    x0, x1 = max(0, int(xx.min()) - 2), min(mask.shape[2], int(xx.max()) + 3)
    sub_m = mask[z0:z1, y0:y1, x0:x1]
    sub_v = vol[z0:z1, y0:y1, x0:x1].astype(np.float32)
    vals = sub_v[sub_m]
    dist = ndi.distance_transform_edt(sub_m)
    dev = np.abs(sub_v - 26500.0)
    dev_thr = float(np.percentile(dev[sub_m], 55.0)) if vals.size > 10 else 0.0
    sub_c = sub_m & ((dist >= 2.2) | (dev >= dev_thr))
    if sub_c.sum() > 0.75 * sub_m.sum():
        sub_c = sub_m & (dist >= max(2.5, float(np.percentile(dist[sub_m], 50.0))))
    core[z0:z1, y0:y1, x0:x1] = sub_c
    return core


# ----------------------------------------------------------------------------
# Run loading
# ----------------------------------------------------------------------------
class Run:
    """Everything the viewer and report need from one run folder."""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        aligned = sorted(p for p in glob.glob(os.path.join(run_dir, "aligned", "sub-*_T1w.bin"))
                         if not p.endswith("_mask.bin"))
        if not aligned:
            raise FileNotFoundError("No aligned volume in %s/aligned" % run_dir)
        self.aligned_path = aligned[0]
        stem = os.path.splitext(os.path.basename(self.aligned_path))[0]
        self.pid = stem[4:stem.find("_", 4)] if "_" in stem[4:] else stem[4:]
        self.vol, self.spacing = vio.read_bin_u16(self.aligned_path)
        mp = self.aligned_path[:-4] + "_mask.bin"
        self.brain = vio.read_raw_mask(mp, self.vol.shape) if os.path.isfile(mp) else self.vol > 0

        seg_p = os.path.join(run_dir, "segmentation", "tumor_segmentation.bin")
        if os.path.isfile(seg_p):
            self.seg_u16, seg_sp = vio.read_bin_u16(seg_p)
            self.spacing = seg_sp                               # engine stamps the aligned spacing
            self.mask = self.seg_u16 > 0
        else:
            self.seg_u16 = None
            self.mask = np.zeros(self.vol.shape, dtype=bool)
        ip = os.path.join(run_dir, "segmentation", "canonical_inner_mask.bin")
        self.inner = vio.read_raw_mask(ip, self.vol.shape) if os.path.isfile(ip) else None

        self.summary = None
        sp = os.path.join(run_dir, "segmentation", "segmentation_summary_v5.csv")
        if os.path.isfile(sp):
            with open(sp, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                self.summary = rows[0]
        self.align_row = None
        ap = os.path.join(run_dir, "aligned", "alignment_manifest.csv")
        if os.path.isfile(ap):
            with open(ap, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                self.align_row = rows[0]
        self.pre_meta = None
        pj = glob.glob(os.path.join(run_dir, "preprocessed", "*.json"))
        if pj:
            with open(pj[0], encoding="utf-8") as f:
                self.pre_meta = json.load(f)
        self.core = compute_inner_core_mask(self.vol, self.mask)
        nz = self.vol[self.vol > 0]
        if nz.size:
            self.p_lo, self.p_hi = (float(v) for v in np.percentile(nz, [1.0, 99.5]))
        else:
            self.p_lo, self.p_hi = 0.0, 1.0

    _anom = None

    @property
    def anomaly(self):
        """Mirror-asymmetry map in [0, 1] (the aligned grid puts the mid-sagittal plane at the centre,
        so the mirror is an exact x-flip, as in the CUDA engine)."""
        if self._anom is None:
            g = ndi.gaussian_filter(self.vol.astype(np.float32), 1.2)
            both = self.brain & self.brain[:, :, ::-1]
            a = np.abs(g - g[:, :, ::-1]) * both
            hi = float(np.percentile(a[both], 99.9)) if both.any() else 1.0
            self._anom = np.clip(a / max(hi, 1.0), 0, 1).astype(np.float32)
        return self._anom

    def tumor_center(self):
        zz, yy, xx = np.nonzero(self.mask)
        if zz.size:
            return int(np.median(zz)), int(np.median(yy)), int(np.median(xx))
        return tuple(s // 2 for s in self.vol.shape)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def build_report(run, demo):
    vz, vy, vx = run.spacing
    voxel_vol = vz * vy * vx
    mask = run.mask
    nvox = int(mask.sum())
    obs_ml = round(nvox * voxel_vol / 1000.0, 2)
    zz, yy, xx = np.nonzero(mask)
    centroid = [round(float(a.mean()), 2) for a in (zz, yy, xx)] if nvox else None
    s = run.summary or {}
    seed = [int(s["seed_z"]), int(s["seed_y"]), int(s["seed_x"])] if s.get("seed_z") else None
    side = s.get("pred_hemi") or (("L" if centroid[2] < (mask.shape[2] - 1) / 2.0 else "R") if centroid else None)

    brain_ref = run.inner if run.inner is not None and run.inner.any() else run.brain
    lm, left = lobe_masks(brain_ref)
    lobe_frac = {k: round(float((mask & v).sum()) / max(nvox, 1), 4) for k, v in lm.items()} if nvox else {}
    detected_lobes = [k for k, f in sorted(lobe_frac.items(), key=lambda kv: -kv[1]) if f >= OVERLAP_TOL]

    rep = {
        "rs_number": run.pid,
        "tumor_detected": nvox > 0,
        "observed_volume_ml": obs_ml,
        "canonical_voxels": nvox,
        "voxel_spacing_mm": [round(vz, 6), round(vy, 6), round(vx, 6)],
        "voxel_volume_mm3": round(voxel_vol, 6),
        "detected_hemisphere": {"L": "Left", "R": "Right"}.get(side, "N/A"),
        "observed_tumor_centroid_voxel_zyx": centroid or "N/A",
        "observed_peak_seed_voxel_zyx": seed or "N/A",
        "lobe_overlap_fraction": lobe_frac,
        "estimated_lobes": detected_lobes,
        "estimated_lobes_note": "GUI estimate: lobes holding >= 15% of tumor voxels, using visualize_results.lobe_masks boxes",
        "canonical_grid_shape_zyx": list(mask.shape),
    }
    if run.align_row:
        rep["alignment_scale_zyx"] = [float(run.align_row[k]) for k in ("scale_z", "scale_y", "scale_x")]
        rep["brain_volume_ml"] = float(run.align_row.get("reconstructed_brain_ml", "nan"))
    if run.pre_meta:
        rep["source_scan"] = run.pre_meta.get("source")
        rep["msp_ncc"] = run.pre_meta.get("msp_ncc")
        if run.pre_meta.get("nyul_note"):
            rep["warning"] = run.pre_meta["nyul_note"]

    met = compute_metrics(run)
    rep["metrics"] = {k: (round(v, 4) if isinstance(v, float) else
                          {a: round(b, 4) for a, b in v.items()} if isinstance(v, dict) else
                          [round(x, 2) for x in v] if isinstance(v, list) else v) for k, v in met.items()}
    rep["metrics_note"] = "confidence is a heuristic from image features (asymmetry contrast, compactness, size, laterality), not a calibrated probability"
    d = demo.get(run.pid)
    if d and nvox:
        reg = target_region_mask(d, lm, left, brain_ref)
        rz, ry, rx = np.nonzero(reg)
        ref_center = [float(rz.mean()), float(ry.mean()), float(rx.mean())] if rz.size else None
        hemi_match = bool(side in d["hemi"])
        ov = float((mask & reg).sum()) / max(nvox, 1)
        sz, sy, sx = seed if seed else [int(round(c)) for c in centroid]
        lobe_match = bool(reg[sz, sy, sx]) or ov >= OVERLAP_TOL
        dist = None
        if ref_center:
            dist = float(np.linalg.norm((np.array(centroid) - np.array(ref_center)) * np.array([vz, vy, vx])))
        act = round(float(d["gt"]), 2)
        clin = {"clinical_location": d["loc"], "pathology": d["patho"], "actual_volume_ml": act,
                "hemisphere_match": hemi_match, "lobe_region_match": lobe_match,
                "location_match": hemi_match and lobe_match, "region_overlap_fraction": round(ov, 4),
                "centroid_distance_to_target_region_mm": round(dist, 2) if dist is not None else "N/A"}
        if act > 0:
            ratio = min(obs_ml, act) / max(obs_ml, act) if obs_ml > 0 else 0.0
            s_dist = 1.0 if (hemi_match and lobe_match) else (
                float(np.exp(-((dist / SPATIAL_TOL_MM) ** 2))) if dist is not None else 1.0)
            clin.update({"volume_ratio": round(ratio, 4), "spatial_weight": round(s_dist, 4),
                         "accuracy": round(ratio * s_dist, 4),
                         "signed_volume_error_ml": round(obs_ml - act, 2),
                         "relative_volume_error_pct": round(100.0 * abs(obs_ml - act) / act, 2),
                         "within_clinical_volume_tol": 100.0 * abs(obs_ml - act) / act <= VOL_REL_TOL_PCT})
        rep["clinical_reference"] = clin
    elif d:
        rep["clinical_reference"] = {"clinical_location": d["loc"], "pathology": d["patho"],
                                     "actual_volume_ml": round(float(d["gt"]), 2)}
    return rep


def _fmt(v):
    if isinstance(v, float):
        return "%.4g" % v
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(_fmt(x) for x in v) + ")"
    return str(v)


def report_markdown(rep):
    lines = ["# %s segmentation report" % rep["rs_number"], ""]
    if rep.get("warning"):
        lines += ["> **Warning:** %s" % rep["warning"], ""]
    if not rep["tumor_detected"]:
        lines += ["**No tumor voxels were segmented.**", ""]
    lines += ["| Field | Value |", "|---|---|"]
    rows = [
        ("Tumor volume", "%.2f mL (%d voxels x %.4f mm3)" % (rep["observed_volume_ml"], rep["canonical_voxels"], rep["voxel_volume_mm3"])),
        ("Hemisphere", rep["detected_hemisphere"]),
        ("Estimated lobes", ", ".join(rep["estimated_lobes"]) or "N/A"),
        ("Centroid (z, y, x)", _fmt(rep["observed_tumor_centroid_voxel_zyx"])),
        ("Peak seed (z, y, x)", _fmt(rep["observed_peak_seed_voxel_zyx"])),
        ("Voxel spacing (z', y', x')", _fmt(rep["voxel_spacing_mm"]) + " mm"),
    ]
    mt = rep.get("metrics", {})
    if "max_diameter_mm" in mt:
        rows += [("Max diameter", "%.1f mm" % mt["max_diameter_mm"]),
                 ("Surface area", "%.1f cm2" % mt["surface_cm2"]),
                 ("Sphericity", "%.2f" % mt["sphericity"]),
                 ("Confidence (heuristic)", "%d / 100" % round(100 * mt["confidence"]))]
    if "brain_volume_ml" in rep:
        rows.append(("Brain volume", "%.1f mL" % rep["brain_volume_ml"]))
    if "alignment_scale_zyx" in rep:
        rows.append(("Alignment scale (z, y, x)", _fmt(rep["alignment_scale_zyx"])))
    lines += ["| %s | %s |" % r for r in rows]
    c = rep.get("clinical_reference")
    if c:
        lines += ["", "## Clinical reference (patient_demographics.csv)", "", "| Field | Value |", "|---|---|"]
        lines += ["| %s | %s |" % (k.replace("_", " ").capitalize(), _fmt(v)) for k, v in c.items()]
    lines += ["", "_Research prototype. Not for clinical use._"]
    return "\n".join(lines)


def save_montage(run, out_png):
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    cz, cy, cx = run.tumor_center()
    vz, vy, vx = run.spacing
    views = [
        ("Axial z=%d" % cz, run.vol[cz], run.mask[cz], run.core[cz], vy / vx),
        ("Coronal y=%d" % cy, run.vol[:, cy], run.mask[:, cy], run.core[:, cy], vz / vx),
        ("Sagittal x=%d" % cx, run.vol[:, :, cx], run.mask[:, :, cx], run.core[:, :, cx], vz / vy),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), facecolor="#090d14")
    for ax, (title, sl, m, core, asp) in zip(axes, views):
        ax.set_facecolor("#090d14")
        ax.imshow(window_t1w(sl.astype(np.float32), run.p_lo, run.p_hi), cmap="gray", vmin=0, vmax=1,
                  origin="lower", aspect=asp, interpolation="bilinear")
        if m.any():
            rgba = np.zeros(m.shape + (4,), dtype=np.float32)
            rgba[m] = [1.0, 0.22, 0.12, 0.34]
            rgba[core] = [1.0, 0.58, 0.05, 0.46]
            ax.imshow(rgba, origin="lower", aspect=asp)
            ax.contour(m.astype(float), levels=[0.5], colors=["#ffeb3b"], linewidths=1.4, origin="lower")
        ax.set_title(title, color="#f0f6fc", fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.suptitle("%s  |  tumor volume %.2f mL" % (run.pid, run.mask.sum() * vz * vy * vx / 1000.0),
                 color="#f0f6fc", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def write_run_report(run_dir, demo_csv=None):
    run = Run(run_dir)
    rep = build_report(run, load_demo(demo_csv))
    rdir = os.path.join(run_dir, "report")
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, "%s.json" % run.pid), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    with open(os.path.join(rdir, "%s.md" % run.pid), "w", encoding="utf-8") as f:
        f.write(report_markdown(rep))
    save_montage(run, os.path.join(rdir, "%s_montage.png" % run.pid))
    return rep


# ----------------------------------------------------------------------------
# Shape / intensity metrics and a heuristic confidence score (GUI additions)
# ----------------------------------------------------------------------------
def compute_metrics(run):
    vz, vy, vx = run.spacing
    vox = vz * vy * vx
    m = run.mask
    n = int(m.sum())
    out = {"volume_ml": n * vox / 1000.0, "brain_ml": float(run.brain.sum()) * vox / 1000.0}
    out["pct_brain"] = 100.0 * out["volume_ml"] / max(out["brain_ml"], 1e-6)
    if n == 0:
        out["confidence"] = 0.0
        return out
    zz, yy, xx = np.nonzero(m)
    out["extent_mm"] = [float((a.max() - a.min() + 1) * s) for a, s in ((zz, vz), (yy, vy), (xx, vx))]
    pts = np.stack([zz * vz, yy * vy, xx * vx], 1).astype(np.float64)
    try:
        from scipy.spatial import ConvexHull
        hv = pts[ConvexHull(pts).vertices] if n > 4 else pts
    except Exception:  # noqa: BLE001  (flat or tiny lesions)
        hv = pts[:: max(1, n // 2000)]
    d = np.sqrt(((hv[:, None, :] - hv[None, :, :]) ** 2).sum(-1))
    out["max_diameter_mm"] = float(d.max()) + float(np.mean([vz, vy, vx]))
    area = None
    try:
        from skimage.measure import marching_cubes, mesh_surface_area
        sl = tuple(slice(max(0, a.min() - 2), a.max() + 3) for a in (zz, yy, xx))
        sub = np.pad(m[sl].astype(np.float32), 1)
        verts, faces, _, _ = marching_cubes(ndi.gaussian_filter(sub, 0.6), 0.5, spacing=(vz, vy, vx))
        area = float(mesh_surface_area(verts, faces))
    except Exception:  # noqa: BLE001
        er = m & ~ndi.binary_erosion(m)
        area = float(er.sum()) * (vox ** (2.0 / 3.0)) * 1.5
    out["surface_cm2"] = area / 100.0
    V = n * vox
    out["sphericity"] = float(min(1.0, (np.pi ** (1 / 3)) * (6 * V) ** (2 / 3) / max(area, 1e-6)))
    out["core_pct"] = 100.0 * float(run.core.sum()) / n
    left = float((xx < (m.shape[2] - 1) / 2.0).mean())
    out["laterality"] = max(left, 1 - left)
    anom = run.anomaly
    out["contrast"] = float(anom[m].mean())
    ring = ndi.binary_dilation(m, iterations=3) & ~m & run.brain
    bg = float(anom[ring].mean()) if ring.any() else 0.0
    mv = float(run.vol[m].mean())
    mir = m[:, :, ::-1]
    out["mirror_ratio"] = mv / max(float(run.vol[mir].mean()), 1.0)
    # heuristic confidence: NOT a calibrated probability
    c_contrast = float(np.clip((out["contrast"] - 0.5 * bg) / 0.30, 0, 1))
    c_shape = float(np.clip((out["sphericity"] - 0.30) / 0.45, 0, 1))
    vml = out["volume_ml"]
    c_size = 1.0 if 1.0 <= vml <= 150 else (vml if vml < 1 else float(np.exp(-(vml - 150) / 100)))
    c_lat = float(np.clip((out["laterality"] - 0.5) / 0.45, 0, 1))
    out["confidence_parts"] = {"Asymmetry contrast": c_contrast, "Compactness": c_shape,
                               "Plausible size": c_size, "Lateralised": c_lat}
    out["confidence"] = 0.4 * c_contrast + 0.2 * c_shape + 0.2 * c_size + 0.2 * c_lat
    return out
