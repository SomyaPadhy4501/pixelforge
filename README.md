# PixelForge

PixelForge is a small open-source library that runs image operations (brighten, contrast, grayscale, invert, threshold) on the GPU, on **NVIDIA (CUDA)** or **Apple (Metal)**, from **Python**.

Its main idea is **fusion**: a whole chain of operations runs in **one pass** over the image, instead of one pass per operation. Each pixel is read once, goes through every step, and is written once. This means less memory traffic, which makes it faster on the same hardware.

```python
import pixelforge as pf

result = pf.Pipeline().brighten(20).contrast(1.3).grayscale().run(image)
```

Status:
- The CPU and CUDA paths are tested.
- The Metal path is written but still has to be tested on a Mac.
- The plan page is [`docs/pixelforge-plan.html`](docs/pixelforge-plan.html).

---

## 1. The files

```
ops.h             the pixel maths, written once, shared by CPU, CUDA and Metal
pixelforge.cpp    the C++ library: CPU loop + picks CPU or GPU
cuda_backend.cu   runs the maths on an NVIDIA GPU
metal_backend.mm  runs the maths on an Apple GPU
pixelforge.py     the Python API (Pipeline)
demo.py           example: load a photo, process it, time CPU vs GPU, save it
Makefile          one command to build the library
```

The pixel maths in `ops.h` is all our own code. The only outside packages are **Pillow** (to read and write image files) and **NumPy** (to hold the pixels in Python), which are what Python users already have.

## 2. How it fits together

```
demo.py (your program)
   │  loads photo.jpg with Pillow → NumPy array of pixels
   ▼
pixelforge.py  (Python API)
   │  turns .brighten(20).contrast(1.3)… into a list of Ops
   │  passes the pixels' memory address + the Op list to C++  (no copy)
   ▼
pixelforge.cpp  pf_run(...)
   │  device="cpu" → run_cpu      device="gpu" → run_cuda or run_metal
   ▼
ops.h  apply_op(pixel, op)   ← the same maths everywhere
```

## 3. The building blocks

### A pixel
```cpp
struct Pixel { uint8_t r, g, b; };
```
- A pixel is 3 numbers, one each for red, green and blue light, from 0 to 255.
- `uint8_t` is exactly 1 byte, so a pixel is 3 bytes.
- Every colour is a mix of the three: (255, 0, 0) is red, (255, 255, 0) is yellow, and (128, 128, 128) is gray.

### An image
An image is `width × height` pixels stored in **one long list, row by row**:

```
row 0: P P P P …
row 1: P P P P …
pixel (x, y) is at index  y * width + x
```

A NumPy array of shape `(height, width, 3)` with type `uint8` has exactly this layout. That's why C++ can read Python's pixels directly, with no copying.

### An operation
```cpp
struct Op { int code; float value; };
```
- An `Op` says **which** operation to run (`code`) and **how much** (`value`).
- For example, `{OP_BRIGHTEN, 20}` means brighten by 20.
- A pipeline is just a list of `Op`s.

## 4. `ops.h`: the maths (shared by everything)

| Op | Maths per channel | Example |
|---|---|---|
| brighten(v) | `x + v` | 100 → 120 |
| contrast(k) | `(x − 128) × k + 128` | pushes values away from middle gray |
| grayscale | `0.299·r + 0.587·g + 0.114·b` into all 3 channels | eyes are most sensitive to green |
| invert | `255 − x` | 0 ↔ 255 |
| threshold(t) | gray > t ? 255 : 0 | black-and-white mask |

**`clamp255`:** a byte can only hold 0 to 255. Without a guard, 250 + 40 = 290 would wrap around to 34, turning a bright pixel almost black. `clamp255` keeps every result inside 0–255, so 290 becomes 255.

**`apply_op(pixel, op)`:**
- Converts the pixel to `float` numbers.
- Runs the one operation chosen by `op.code`.
- Clamps the result and returns a new pixel.

**Why one file works on CPU, CUDA and Metal:**
- `PF_FN` becomes `__host__ __device__ inline` when compiled by CUDA. This tells CUDA the function may run on both the CPU and the GPU.
- Everywhere else, `PF_FN` becomes just `inline`.
- `#ifndef __METAL_VERSION__` skips `<cstdint>` when Metal compiles the file, because Metal already knows `uint8_t`.
- The op codes are `#define`s, which work the same way in all three languages.

## 5. Fusion: the core idea

Each backend runs the same small loop:

```cpp
Pixel p = pixels[i];              // read the pixel ONCE
for (int k = 0; k < n_ops; k++)
    p = apply_op(p, ops[k]);      // all steps, still in fast local storage
pixels[i] = p;                    // write it ONCE
```

```
One op at a time:  memory → brighten → memory → contrast → memory → grayscale → memory
Fused:             memory → brighten → contrast → grayscale → memory
```

Image operations do very little maths per pixel, so the slow part is **moving the image through memory**. Fusion moves it once, however many steps there are.

## 6. `pixelforge.cpp`: the library entry point

- **`run_cpu`:** the fused loop above, run over every pixel on the CPU.
- **`pf_run(data, width, height, ops, n_ops, use_gpu)`:** the one function Python calls.
  - `reinterpret_cast<Pixel*>(data)` says "treat these raw bytes as Pixels". This works because both are r, g, b, r, g, b, …
  - If `use_gpu` is 0, it calls `run_cpu`.
  - Otherwise it calls `run_cuda` or `run_metal`, depending on how the library was built.
  - It returns 0 for success and −1 for failure.
- **`pf_backend()`:** tells Python which GPU backend was built in: `"cuda"`, `"metal"` or `"none"`.
- **`extern "C"`:** keeps these function names plain, so Python's `ctypes` can find them.
- **`#ifdef PF_CUDA` / `#ifdef PF_METAL`:** only the backend for your machine is compiled in. The Makefile sets these flags.

## 7. `cuda_backend.cu`: NVIDIA GPUs

A GPU runs thousands of small **threads** at the same time. Here, **one thread handles one pixel**.

**The kernel `pipeline_kernel`:**
- `i = blockIdx.x * blockDim.x + threadIdx.x` is this thread's number, which is also its pixel's index.
- Threads come in **blocks** of 256. The launch creates enough blocks to cover every pixel.
- `if (i >= count) return;` makes the spare threads in the last block do nothing.
- Each thread runs the fused loop for its one pixel.

**`run_cuda`, step by step:**
1. `cudaMalloc`: reserve memory on the GPU, for the pixels and for the op list.
2. `cudaMemcpy` (host → device): copy them from computer memory to GPU memory.
3. `pipeline_kernel<<<blocks, threads>>>`: launch the kernel.
4. `cudaMemcpy` (device → host): copy the results back. This also waits for the GPU to finish.
5. `cudaFree`: release the GPU memory.

**Build flags:**
- `-arch=native` compiles the kernel for whatever NVIDIA GPU is in the machine doing the build.
- `--fmad=false` stops the GPU from merging a multiply and an add into one less-rounded step. That keeps GPU pixels **exactly** equal to CPU pixels.

## 8. `metal_backend.mm`: Apple GPUs

The file is Objective-C++ (`.mm`), the language Apple's Metal API is written for. The idea is the same as CUDA:

**The first call sets everything up, and the result is kept for later calls:**
1. `MTLCreateSystemDefaultDevice`: find the Mac's GPU.
2. Read `ops.h` as text, and glue it to the kernel text (`kernel_source`).
3. `newLibraryWithSource`: compile the whole thing at runtime into Metal Shading Language for this GPU.
4. Create a **pipeline**, the compiled kernel ready to run, and a **command queue**, the line where GPU work waits.

**Every call:**
1. Put the pixels in a Metal buffer. On Apple chips, the CPU and GPU share the same memory, so this is a quick copy within RAM.
2. Encode the commands: which kernel, which buffers, and the number of threads (one per pixel).
3. `commit` sends the work to the GPU, and `waitUntilCompleted` waits for it to finish.
4. Copy the results back into the NumPy array.

In the kernel:
- `uint i [[thread_position_in_grid]]` is Metal's version of CUDA's thread number.
- `device` marks GPU memory the kernel can write to, and `constant` marks small read-only data, here the op list.

## 9. `pixelforge.py`: the Python API

- **`Op`:** a `ctypes.Structure` with the same layout as the C++ `Op` (an `int` followed by a `float`).
- **Loading the library:** it loads `libpixelforge.so` (Linux) or `libpixelforge.dylib` (Mac) from the same folder as `pixelforge.py`.
- **`argtypes`:** tells Python the C function's argument types, so a value like `1.3` is passed as a real `float`.
- **`Pipeline`:** each method (`brighten`, `contrast`, …) adds one `Op` to a list and returns `self`, so calls can be chained.
- **`run(image, device)`:**
  - Checks the image is a `height × width × 3` array of `uint8`.
  - Copies it, so your original image isn't changed.
  - Calls `pf_run` and returns the new image.

## 10. `demo.py`: what it shows

1. It loads a photo with Pillow and turns it into a NumPy array.
2. It runs `brighten(20) → contrast(1.3) → grayscale` on the **CPU**, times it and saves `out_cpu.png`.
3. It runs the same pipeline on the **GPU** once to warm up, because the first run sets up the GPU. Then it runs it again and times that run.
4. It runs the 3 operations **one at a time** on the GPU, to compare against fusion.
5. It checks the biggest difference between CPU and GPU pixels, which should be **0**. Then it saves `out_gpu.png`.

An example run on a 1920×1080 photo with an NVIDIA GPU:
```
CPU, fused:            ~20–35 ms
GPU, fused (1 trip):   ~3 ms
GPU, one op at a time: ~14 ms
biggest CPU vs GPU pixel difference: 0
```
GPU times include copying the image to the GPU and back.

## 11. Build and run

### Windows PC with NVIDIA (inside WSL2 Ubuntu)
You need the CUDA toolkit (`nvcc`), `make`, and the Python packages:
```bash
sudo apt install build-essential python3-numpy python3-pil
cd "/mnt/c/Users/aryan/Desktop/Accelerated Image Processing Library"
make
python3 demo.py photo.jpg
```

### Mac (Apple Silicon)
You need the Xcode command line tools (`xcode-select --install`) and the Python packages (`pip3 install numpy pillow`):
```bash
make
python3 demo.py photo.jpg
```

### Any machine, CPU only
```bash
make cpu
python3 demo.py photo.jpg
```

`make clean` deletes the built library and the output images.

## 12. Words you'll see

| Word | Meaning |
|---|---|
| kernel | a function that runs on the GPU, once per thread |
| thread / block | one GPU worker; threads are launched in groups called blocks (CUDA) or threadgroups (Metal) |
| host / device | the CPU and its memory / the GPU and its memory |
| fusion | doing several operations in one pass over the image |
| clamp | forcing a value back into the allowed range (0–255) |
| shared library | compiled code other programs load at runtime (`.so` on Linux, `.dylib` on Mac) |
| ctypes | Python's built-in way to call C functions in a shared library |

## 13. What's next
- Test the Metal backend on a Mac.
- Neighbourhood operations (blur, edge detection), where each pixel needs its neighbours.
- Keep images on the GPU between calls, so they don't need to be copied every time.
- Generate one specialised kernel per pipeline at runtime, instead of looping over an op list.
- Port the host side to Rust and package it for `pip install`.
