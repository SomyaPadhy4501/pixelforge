import sys
import time

import numpy as np
from PIL import Image

import pixelforge as pf

if len(sys.argv) < 4:
    print("usage: python3 cli.py photo.jpg out.png op op:value op:value,value ...")
    print("example: python3 cli.py wafer.png out.png grayscale gaussian_blur:2 edges threshold:60")
    print()
    for group, ops in pf.OPERATIONS.items():
        print(f"{group}:")
        for name, params in ops.items():
            defaults = ",".join(str(v) for v in params.values())
            print(f"  {name}" + (f":{defaults}   ({', '.join(params)})" if params else ""))
    sys.exit(1)

image = np.array(Image.open(sys.argv[1]).convert("RGB"))
height, width, _ = image.shape

pipeline = pf.Pipeline()
steps = []
for arg in sys.argv[3:]:
    name, _, values = arg.partition(":")
    numbers = [float(v) for v in values.split(",")] if values else []
    pipeline.then(name, *numbers)
    steps.append((name, numbers))

passes, out_w, out_h = pipeline.plan(width, height)
print(f"input {width} x {height}  ->  output {out_w} x {out_h}")
print(f"{len(pipeline.ops)} operations  ->  {passes} passes over the image")
print(f"GPU backend: {pf.gpu_backend()}")

start = time.perf_counter()
result = pipeline.run(image, device="cpu")
print(f"CPU (all cores):           {(time.perf_counter() - start) * 1000:7.1f} ms")

if pf.gpu_backend() != "none":
    pipeline.run(image, device="gpu")

    start = time.perf_counter()
    gpu_result = pipeline.run(image, device="gpu")
    print(f"GPU, fused:                {(time.perf_counter() - start) * 1000:7.1f} ms")

    start = time.perf_counter()
    step_result = image
    for name, numbers in steps:
        step_result = pf.Pipeline().then(name, *numbers).run(step_result, device="gpu")
    print(f"GPU, one op at a time:     {(time.perf_counter() - start) * 1000:7.1f} ms")

    difference = np.abs(result.astype(int) - gpu_result.astype(int)).max()
    print(f"biggest CPU vs GPU pixel difference: {difference}")
    result = gpu_result

Image.fromarray(result).save(sys.argv[2])
print(f"saved {sys.argv[2]}")
