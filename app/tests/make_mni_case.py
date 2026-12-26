"""Realistic test case: MNI152 template (from nilearn, offline) placed in the 192x224x192 canonical
grid as an *aligned* volume + mask, with a synthetic ring-enhancing lesion. Also writes 2 healthy
baselines. Usage: python make_mni_case.py <out_dir>"""
import os, sys
import numpy as np
from scipy import ndimage as ndi
from nilearn import datasets
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import volume_io as vio

out = sys.argv[1]
t = datasets.load_mni152_template(resolution=1).get_fdata().astype(np.float32)   # x, y, z (RAS)
def fit(a, n):
    d = n - a.shape[0]
    return np.pad(a, ((d // 2, d - d // 2),) + ((0, 0),) * (a.ndim - 1)) if d > 0 else a[(-d) // 2:(-d) // 2 + n]
t = fit(t, 192); t = np.moveaxis(fit(np.moveaxis(t, 1, 0), 224), 0, 1); t = np.moveaxis(fit(np.moveaxis(t, 2, 0), 192), 0, 2)
vol = np.transpose(t, (2, 1, 0)).copy()          # -> z, y, x
brain = ndi.binary_fill_holes(ndi.binary_closing(vol > 0.12, iterations=2))
brain = ndi.binary_opening(brain, iterations=1)
rng = np.random.default_rng(1)

def to_u16(v, m):
    s = np.where(m, np.clip(v / np.percentile(v[m], 99.8), 0, 1) * 52000 + 2000, 0)
    return np.clip(s, 0, 65535).astype(np.uint16)

os.makedirs(os.path.join(out, "baseline"), exist_ok=True)
sp = (1.0, 1.0, 1.0)
for i in range(2):
    b = vol + rng.normal(0, 0.01, vol.shape).astype(np.float32)
    p = os.path.join(out, "baseline", "base%d.bin" % (i + 1))
    vio.write_bin_u16(p, to_u16(b, brain), sp)
    brain.astype(np.uint8).tofile(p[:-4] + "_mask.bin")

zz, yy, xx = np.ogrid[:192, :224, :192]
c = (118, 150, 62)                                # z, y, x : left fronto-parietal
r = np.sqrt(((zz - c[0]) / 1.0) ** 2 + ((yy - c[1]) / 1.15) ** 2 + ((xx - c[2]) / 0.95) ** 2)
noise = ndi.gaussian_filter(rng.normal(0, 1, vol.shape), 3) * 12
r = r + noise
v = vol.copy()
edema = (r < 24) & brain
v[edema] = v[edema] * 0.78
ring = (r < 15) & brain
v[ring] = 0.95 + 0.05 * rng.random(ring.sum())
core = (r < 9.5) & brain
v[core] = 0.22 + 0.05 * rng.random(core.sum())
v = np.where(brain, ndi.gaussian_filter(v, 0.7), 0)
os.makedirs(os.path.join(out, "case"), exist_ok=True)
p = os.path.join(out, "case", "sub-RS101_T1w.bin")
vio.write_bin_u16(p, to_u16(v, brain), (1.02, 0.98, 1.01))
brain.astype(np.uint8).tofile(p[:-4] + "_mask.bin")
print("lesion (r<15) %.1f mL" % (ring.sum() / 1000))
