"""Read/write helpers for the project's 18-byte-header .bin volumes.

Header: <3H3f = dim_z, dim_y, dim_x, vz, vy, vx, then a C-order (z, y, x) payload.
Same format as preprocess_export.py, align_canonical.py, verify_py.py and the CUDA engine.
"""
import os
import struct

import numpy as np

HEADER_FMT = "<3H3f"
HEADER_BYTES = 18
GRID_ZYX = (192, 224, 192)
NVOX = GRID_ZYX[0] * GRID_ZYX[1] * GRID_ZYX[2]


def read_header(path):
    with open(path, "rb") as f:
        dz, dy, dx, vz, vy, vx = struct.unpack(HEADER_FMT, f.read(HEADER_BYTES))
    return (dz, dy, dx), (float(vz), float(vy), float(vx))


def bin_dtype(path):
    """Guess payload dtype from file size: 'uint16' or 'float32'."""
    dims, _ = read_header(path)
    n = dims[0] * dims[1] * dims[2]
    size = os.path.getsize(path) - HEADER_BYTES
    if size == n * 2:
        return "uint16"
    if size == n * 4:
        return "float32"
    raise ValueError("%s: payload of %d bytes does not match dims %s" % (path, size, dims))


def read_bin(path):
    """Return (array zyx, spacing (vz, vy, vx)). uint16 or float32 depending on the file."""
    dims, sp = read_header(path)
    dt = "<u2" if bin_dtype(path) == "uint16" else "<f4"
    with open(path, "rb") as f:
        f.seek(HEADER_BYTES)
        arr = np.frombuffer(f.read(), dtype=dt).reshape(dims)
    return arr, sp


def read_bin_u16(path):
    """Read a .bin and always return uint16 (float32 [0,1] files are scaled like preprocess_export)."""
    arr, sp = read_bin(path)
    if arr.dtype != np.uint16:
        arr = np.where(arr > 0, np.clip(np.rint(arr * 65535.0), 1, 65535), 0).astype(np.uint16)
    return arr, sp


def write_bin_u16(path, arr_zyx, spacing):
    arr = np.ascontiguousarray(arr_zyx, dtype="<u2")
    dz, dy, dx = arr.shape
    with open(path, "wb") as f:
        f.write(struct.pack(HEADER_FMT, dz, dy, dx, *[float(s) for s in spacing]))
        f.write(arr.tobytes(order="C"))


def read_raw_mask(path, shape=GRID_ZYX):
    """Header-less uint8 mask written by align_canonical.py / the CUDA engine."""
    return np.fromfile(path, dtype=np.uint8).reshape(shape) > 0
