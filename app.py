import base64
import io
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from PIL import Image

import pixelforge as pf

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000


def make_sample_wafer(size=1024):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    rng = np.random.default_rng(7)
    inside = (x - size / 2) ** 2 + (y - size / 2) ** 2 < (size * 0.46) ** 2
    dies = ((x // 64 + y // 64) % 2) * 6
    gray = np.where(inside, 120 + dies + rng.normal(0, 5, (size, size)), 25)

    scratch = (np.abs((y - 0.33 * size) - 0.45 * (x - 0.3 * size)) < 2.5) & (x > 0.3 * size) & (x < 0.72 * size)
    gray[scratch & inside] = 210
    for cx, cy in ((0.62, 0.66), (0.35, 0.6), (0.7, 0.4)):
        gray[(x - cx * size) ** 2 + (y - cy * size) ** 2 < 36] = 40

    rgb = np.stack([gray * 0.85, gray * 0.92, gray], axis=2)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def to_png_text(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def timed(work):
    start = time.perf_counter()
    result = work()
    return result, (time.perf_counter() - start) * 1000


image = make_sample_wafer()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        global image
        if self.path == "/":
            with open(os.path.join(HERE, "app.html"), "rb") as f:
                self.send(200, f.read(), "text/html; charset=utf-8")
        elif self.path == "/ops":
            self.send_json(200, {"groups": pf.OPERATIONS, "backend": pf.gpu_backend()})
        elif self.path == "/sample":
            image = make_sample_wafer()
            self.send_json(200, {"image": to_png_text(image)})
        else:
            self.send(404, b"not found", "text/plain")

    def do_POST(self):
        global image
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            if self.path == "/upload":
                try:
                    image = np.array(Image.open(io.BytesIO(body)).convert("RGB"))
                except OSError:
                    raise ValueError("could not read that file as an image")
                self.send_json(200, {"width": image.shape[1], "height": image.shape[0]})
            elif self.path == "/run":
                self.send_json(200, run_pipeline(json.loads(body)["ops"]))
            else:
                self.send(404, b"not found", "text/plain")
        except Exception as error:
            self.send_json(400, {"error": str(error)})

    def send_json(self, status, data):
        self.send(status, json.dumps(data).encode(), "application/json")

    def send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def run_pipeline(steps):
    pipeline = pf.Pipeline()
    for name, values in steps:
        pipeline.then(name, *values)

    height, width, _ = image.shape
    passes, out_w, out_h = pipeline.plan(width, height)
    result, cpu_ms = timed(lambda: pipeline.run(image, "cpu"))
    reply = {"ops": len(steps), "passes": passes, "width": out_w, "height": out_h, "cpu_ms": cpu_ms}

    if pf.gpu_backend() != "none":
        gpu_result, reply["gpu_ms"] = timed(lambda: pipeline.run(image, "gpu"))

        def one_at_a_time():
            step = image
            for name, values in steps:
                step = pf.Pipeline().then(name, *values).run(step, "gpu")
            return step

        _, reply["separate_ms"] = timed(one_at_a_time)
        reply["difference"] = int(np.abs(result.astype(int) - gpu_result.astype(int)).max())
        result = gpu_result

    reply["image"] = to_png_text(result)
    return reply


if pf.gpu_backend() != "none":
    pf.Pipeline().brighten(1).run(np.zeros((8, 8, 3), np.uint8), "gpu")

print(f"PixelForge app running: open http://localhost:{PORT}  (GPU backend: {pf.gpu_backend()})")
HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
