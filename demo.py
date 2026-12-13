import sys
import time

import numpy as np
from PIL import Image

import pixelforge as pf

if len(sys.argv) < 2:
    print("usage: python3 demo.py photo.jpg")
    sys.exit(1)

image = np.array(Image.open(sys.argv[1]).convert("RGB"))
print(f"loaded {sys.argv[1]}: {image.shape[1]} x {image.shape[0]}")
print(f"GPU backend: {pf.gpu_backend()}")

pipeline = pf.Pipeline().brighten(20).contrast(1.3).grayscale()

start = time.perf_counter()
cpu_result = pipeline.run(image, device="cpu")
print(f"CPU, fused:            {(time.perf_counter() - start) * 1000:.1f} ms")
Image.fromarray(cpu_result).save("out_cpu.png")

if pf.gpu_backend() == "none":
    print("no GPU backend built, skipping GPU")
    sys.exit(0)

pipeline.run(image, device="gpu")

start = time.perf_counter()
gpu_result = pipeline.run(image, device="gpu")
print(f"GPU, fused (1 trip):   {(time.perf_counter() - start) * 1000:.1f} ms")

start = time.perf_counter()
step = pf.Pipeline().brighten(20).run(image, device="gpu")
step = pf.Pipeline().contrast(1.3).run(step, device="gpu")
step = pf.Pipeline().grayscale().run(step, device="gpu")
print(f"GPU, one op at a time: {(time.perf_counter() - start) * 1000:.1f} ms")

difference = np.abs(cpu_result.astype(int) - gpu_result.astype(int)).max()
print(f"biggest CPU vs GPU pixel difference: {difference}")
Image.fromarray(gpu_result).save("out_gpu.png")
print("saved out_cpu.png and out_gpu.png")
