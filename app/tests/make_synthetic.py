"""Make a synthetic T1w head (scalp, skull gap, GM/WM, bright lesion) for smoke tests."""
import sys
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

out = sys.argv[1]
shape = (170, 210, 180)          # x, y, z voxels at 1.1 mm
zoom = 1.1
x, y, z = np.meshgrid(*[(np.arange(n) - n / 2) * zoom for n in shape], indexing="ij")
rng = np.random.default_rng(0)

def ell(a, b, c, cx=0, cy=0, cz=0):
    return ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 + ((z - cz) / c) ** 2

vol = np.zeros(shape, np.float32)
vol[ell(84, 104, 88) <= 1] = 700          # scalp
vol[ell(78, 98, 82) <= 1] = 60            # skull + CSF gap (dark)
brain = ell(68, 86, 70, cz=4) <= 1
vol[brain] = 620                          # grey matter
vol[ell(58, 74, 58, cz=4) <= 1] = 860     # white matter
vol[ell(6, 14, 12, cz=8) <= 1] = 150      # ventricles (midline)
lesion = ell(13, 15, 12, cx=-30, cy=25, cz=20) <= 1   # left frontal lesion
vol[lesion] = 1150
vessels = brain & (rng.random(shape) < 0.012)
vol[ndi.binary_dilation(vessels)] = 2400   # bright vessels/fat so WM sits mid-scale after Nyul
vol = ndi.gaussian_filter(vol, 1.0) + rng.normal(0, 20, shape).astype(np.float32)
vol = np.clip(vol, 0, None)
aff = np.diag([zoom, zoom, zoom, 1.0])
nib.save(nib.Nifti1Image(vol.astype(np.float32), aff), out)
print("wrote", out, "lesion voxels", int(lesion.sum()), "~%.1f mL" % (lesion.sum() * zoom ** 3 / 1000))
