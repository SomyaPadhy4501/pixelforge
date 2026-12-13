import ctypes
import os
import sys

import numpy as np


class Op(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_int),
        ("a", ctypes.c_float),
        ("b", ctypes.c_float),
        ("c", ctypes.c_float),
        ("d", ctypes.c_float),
    ]


BRIGHTEN, CONTRAST, GRAYSCALE, INVERT, THRESHOLD, SEPIA = 0, 1, 2, 3, 4, 5
SATURATION, HUE_SHIFT, CHANNEL, POSTERIZE, VIGNETTE = 6, 7, 8, 9, 10
BOX_BLUR, GAUSSIAN_BLUR, MEDIAN, SHARPEN, EDGES, EMBOSS = 20, 21, 22, 23, 24, 25
FLIP_H, FLIP_V, ROTATE_CW, ROTATE_CCW, CROP, RESIZE = 30, 31, 32, 33, 34, 35
EQUALIZE, DITHER = 40, 41

OPERATIONS = {
    "colour": {
        "brighten": {"amount": 40},
        "contrast": {"factor": 1.5},
        "grayscale": {},
        "invert": {},
        "threshold": {"level": 128},
        "sepia": {},
        "saturation": {"factor": 1.5},
        "hue_shift": {"degrees": 90},
        "channel_red": {},
        "channel_green": {},
        "channel_blue": {},
        "posterize": {"levels": 4},
        "vignette": {"strength": 0.5},
    },
    "neighbourhood": {
        "box_blur": {"radius": 2},
        "gaussian_blur": {"radius": 2},
        "median": {"radius": 1},
        "sharpen": {"amount": 1},
        "edges": {},
        "emboss": {},
    },
    "geometry": {
        "flip_horizontal": {},
        "flip_vertical": {},
        "rotate_cw": {},
        "rotate_ccw": {},
        "crop": {"x": 0, "y": 0, "width": 200, "height": 200},
        "resize": {"width": 640, "height": 640},
    },
    "whole image": {
        "equalize": {},
        "dither": {"levels": 2},
    },
}

lib_name = "libpixelforge.dylib" if sys.platform == "darwin" else "libpixelforge.so"
lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), lib_name)
lib = ctypes.CDLL(lib_path)

bytes_pointer = ctypes.POINTER(ctypes.c_uint8)
int_pointer = ctypes.POINTER(ctypes.c_int)
lib.pf_plan.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(Op), ctypes.c_int, int_pointer, int_pointer]
lib.pf_plan.restype = ctypes.c_int
lib.pf_run.argtypes = [bytes_pointer, ctypes.c_int, ctypes.c_int, bytes_pointer, ctypes.POINTER(Op), ctypes.c_int, ctypes.c_int]
lib.pf_run.restype = ctypes.c_int
lib.pf_backend.restype = ctypes.c_char_p

backend = lib.pf_backend().decode()


def limit(value, low, high):
    return min(max(int(value), low), high)


class Pipeline:
    def __init__(self):
        self.ops = []

    def add(self, code, a=0, b=0, c=0, d=0):
        self.ops.append(Op(code, a, b, c, d))
        return self

    def then(self, name, *values):
        if not any(name in group for group in OPERATIONS.values()):
            raise ValueError(f"unknown operation '{name}'")
        return getattr(self, name)(*values)

    def brighten(self, amount=40): return self.add(BRIGHTEN, amount)
    def contrast(self, factor=1.5): return self.add(CONTRAST, factor)
    def grayscale(self): return self.add(GRAYSCALE)
    def invert(self): return self.add(INVERT)
    def threshold(self, level=128): return self.add(THRESHOLD, level)
    def sepia(self): return self.add(SEPIA)
    def saturation(self, factor=1.5): return self.add(SATURATION, factor)
    def hue_shift(self, degrees=90): return self.add(HUE_SHIFT, degrees)
    def channel_red(self): return self.add(CHANNEL, 0)
    def channel_green(self): return self.add(CHANNEL, 1)
    def channel_blue(self): return self.add(CHANNEL, 2)
    def posterize(self, levels=4): return self.add(POSTERIZE, limit(levels, 2, 256))
    def vignette(self, strength=0.5): return self.add(VIGNETTE, strength)

    def box_blur(self, radius=2): return self.add(BOX_BLUR, limit(radius, 1, 8))
    def gaussian_blur(self, radius=2): return self.add(GAUSSIAN_BLUR, limit(radius, 1, 8))
    def median(self, radius=1): return self.add(MEDIAN, limit(radius, 1, 3))
    def sharpen(self, amount=1): return self.add(SHARPEN, amount)
    def edges(self): return self.add(EDGES)
    def emboss(self): return self.add(EMBOSS)

    def flip_horizontal(self): return self.add(FLIP_H)
    def flip_vertical(self): return self.add(FLIP_V)
    def rotate_cw(self): return self.add(ROTATE_CW)
    def rotate_ccw(self): return self.add(ROTATE_CCW)
    def crop(self, x=0, y=0, width=200, height=200): return self.add(CROP, x, y, width, height)
    def resize(self, width=640, height=640): return self.add(RESIZE, width, height)

    def equalize(self): return self.add(EQUALIZE)
    def dither(self, levels=2): return self.add(DITHER, limit(levels, 2, 256))

    def plan(self, width, height):
        ops = (Op * len(self.ops))(*self.ops)
        out_w, out_h = ctypes.c_int(), ctypes.c_int()
        passes = lib.pf_plan(width, height, ops, len(self.ops), ctypes.byref(out_w), ctypes.byref(out_h))
        return passes, out_w.value, out_h.value

    def run(self, image, device="auto"):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be a height x width x 3 array of uint8")
        if device == "auto":
            device = "cpu" if backend == "none" else "gpu"
        if device not in ("cpu", "gpu"):
            raise ValueError("device must be 'auto', 'cpu' or 'gpu'")
        if device == "gpu" and backend == "none":
            raise RuntimeError("no GPU backend on this machine; use device='cpu' or 'auto'")

        src = np.ascontiguousarray(image)
        height, width, _ = src.shape
        _, out_w, out_h = self.plan(width, height)
        out = np.empty((out_h, out_w, 3), dtype=np.uint8)
        ops = (Op * len(self.ops))(*self.ops)

        status = lib.pf_run(
            src.ctypes.data_as(bytes_pointer),
            width,
            height,
            out.ctypes.data_as(bytes_pointer),
            ops,
            len(self.ops),
            1 if device == "gpu" else 0,
        )
        if status != 0:
            raise RuntimeError(f"PixelForge failed on {device} (backend: {backend})")
        return out
