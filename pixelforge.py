import ctypes
import os
import sys

import numpy as np


class Op(ctypes.Structure):
    _fields_ = [("code", ctypes.c_int), ("value", ctypes.c_float)]


BRIGHTEN = 0
CONTRAST = 1
GRAYSCALE = 2
INVERT = 3
THRESHOLD = 4

lib_name = "libpixelforge.dylib" if sys.platform == "darwin" else "libpixelforge.so"
lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), lib_name)
lib = ctypes.CDLL(lib_path)

lib.pf_run.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(Op),
    ctypes.c_int,
    ctypes.c_int,
]
lib.pf_run.restype = ctypes.c_int
lib.pf_backend.restype = ctypes.c_char_p


def gpu_backend():
    return lib.pf_backend().decode()


class Pipeline:
    def __init__(self):
        self.ops = []

    def brighten(self, amount):
        self.ops.append(Op(BRIGHTEN, amount))
        return self

    def contrast(self, factor):
        self.ops.append(Op(CONTRAST, factor))
        return self

    def grayscale(self):
        self.ops.append(Op(GRAYSCALE, 0))
        return self

    def invert(self):
        self.ops.append(Op(INVERT, 0))
        return self

    def threshold(self, level):
        self.ops.append(Op(THRESHOLD, level))
        return self

    def run(self, image, device="gpu"):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be a height x width x 3 array of uint8")
        if device not in ("cpu", "gpu"):
            raise ValueError("device must be 'cpu' or 'gpu'")

        out = np.ascontiguousarray(image).copy()
        height, width, _ = out.shape
        ops = (Op * len(self.ops))(*self.ops)

        status = lib.pf_run(
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            width,
            height,
            ops,
            len(self.ops),
            1 if device == "gpu" else 0,
        )
        if status != 0:
            raise RuntimeError(f"PixelForge failed on {device} (GPU backend: {gpu_backend()})")
        return out
