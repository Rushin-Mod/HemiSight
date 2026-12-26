"""Checks that this PC can run the CUDA engine, using only the NVIDIA driver (no CUDA toolkit needed).

The engine is built with CUDA 13, which needs driver 580 or newer and a Turing or newer card
(GTX 16 series, RTX 20 series and later).
"""
import ctypes
import os

MIN_CUDA = 13000
MIN_ARCH = 75                                    # compute capability 7.5 = Turing


def _driver():
    try:
        return ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None


def cards(lib):
    """[(name, compute capability x 10)] for each NVIDIA card."""
    n = ctypes.c_int()
    if lib.cuInit(0) != 0 or lib.cuDeviceGetCount(ctypes.byref(n)) != 0:
        return []
    out = []
    for i in range(n.value):
        dev, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        name = ctypes.create_string_buffer(128)
        if lib.cuDeviceGet(ctypes.byref(dev), i) != 0:
            continue
        lib.cuDeviceGetName(name, 128, dev)
        lib.cuDeviceGetAttribute(ctypes.byref(major), 75, dev)      # COMPUTE_CAPABILITY_MAJOR
        lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)      # COMPUTE_CAPABILITY_MINOR
        out.append((name.value.decode(errors="replace"), major.value * 10 + minor.value))
    return out


def problems():
    """Plain-language reasons why the engine cannot run here (empty = OK)."""
    lib = _driver()
    if lib is None:
        return ["HemiSight needs an NVIDIA graphics card with its driver installed. None was found. "
                "You can still open and review saved runs."]
    found = cards(lib)
    if not found:
        return ["The NVIDIA driver found no usable graphics card. You can still open and review saved runs."]
    version = ctypes.c_int()
    lib.cuDriverGetVersion(ctypes.byref(version))
    if version.value < MIN_CUDA:
        return ["The NVIDIA driver is too old. Update it to version 580 or newer from nvidia.com/drivers."]
    # The engine always uses the first card.
    name, arch = found[0]
    if arch < MIN_ARCH:
        return ["%s is too old for the detection engine. It needs a GTX 16 series, RTX 20 series or newer card." % name]
    return []
