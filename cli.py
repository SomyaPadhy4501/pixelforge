import sys
import time

import numpy as np
from PIL import Image

import pixelforge as pf

if len(sys.argv) < 4:
    print("usage:   python3 cli.py photo.jpg out.png op op:value op:value,value ...")
    print("example: python3 cli.py wafer.png out.png grayscale gaussian_blur:2 edges threshold:60")
    for group, ops in pf.OPERATIONS.items():
        names = [name + (":" + ",".join(params) if params else "") for name, params in ops.items()]
        print(f"  {group}: {'  '.join(names)}")
    sys.exit(1)

image = np.array(Image.open(sys.argv[1]).convert("RGB"))
pipeline = pf.Pipeline()
for arg in sys.argv[3:]:
    name, _, values = arg.partition(":")
    pipeline.then(name, *[float(v) for v in values.split(",") if v])

passes, width, height = pipeline.plan(image.shape[1], image.shape[0])
start = time.perf_counter()
result = pipeline.run(image)
ms = (time.perf_counter() - start) * 1000

Image.fromarray(result).save(sys.argv[2])
device = "cpu" if pf.backend == "none" else pf.backend
print(f"{len(pipeline.ops)} ops -> {passes} passes on {device} in {ms:.1f} ms, saved {width} x {height} image to {sys.argv[2]}")
