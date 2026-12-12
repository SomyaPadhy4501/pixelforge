# PixelForge

GPU-accelerated image processing that fuses chains of image operations into fewer CUDA kernels, for less memory traffic and lower latency on the GPU you already have.

- Rust core (graph, fusion planner, runtime) + CUDA C++ kernels compiled at runtime for the user's GPU
- Python (PyO3) and C/C++ APIs
- Targets: AI inference preprocessing, semiconductor defect detection, industrial inspection, real-time video

Status: planning. Open [`docs/pixelforge-plan.html`](docs/pixelforge-plan.html) in a browser for the architecture, workflow, roadmap and study path.
