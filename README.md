# PixelForge

PixelForge is a small open-source image processing library. It runs **26 image operations** on the CPU, on **NVIDIA GPUs (CUDA)** or on **Apple GPUs (Metal)**, and you call it from **Python**. It also comes with a **command-line tool** and a **browser app**.

Its main idea is **fusion**: when operations can share a pass, a whole chain of them runs in **one pass** over the image instead of one pass per operation. Each pixel is read once, goes through every step, and is written once. Less memory traffic means more images per second on the same hardware.

```python
import pixelforge as pf

result = pf.Pipeline().grayscale().gaussian_blur(2).edges().threshold(60).run(image)
```

Status:
- The CPU and CUDA paths are tested: every operation gives **exactly the same pixels** on both.
- The Metal path is written but still has to be tested on a Mac.
- The plan page is [`docs/pixelforge-plan.html`](docs/pixelforge-plan.html).

---

## 1. The files

```
ops.h             the pixel maths for every operation, written once, shared by CPU, CUDA and Metal
pixelforge.cpp    the C++ library: plans the passes, runs them on CPU threads or the GPU
cuda_backend.cu   runs the passes on an NVIDIA GPU
metal_backend.mm  runs the passes on an Apple GPU
pixelforge.py     the Python API (Pipeline) and the list of operations
cli.py            command-line tool: photo in, photo out
app.py            the browser app's small web server
app.html          the browser app's page
Makefile          one command to build the library; picks Metal, CUDA or CPU for this machine
```

All the image maths is our own C++ code. The only outside packages are **Pillow** (to read and write image files) and **NumPy** (to hold the pixels in Python), which Python users already have.

## 2. How it fits together

```
cli.py / app.py / your own program
   │  loads photo.jpg with Pillow → NumPy array of pixels
   ▼
pixelforge.py   Pipeline().grayscale().gaussian_blur(2)…   → a list of Ops
   │  passes the pixels' memory address + the Op list to C++ (no copy)
   ▼
pixelforge.cpp  pf_run(...)
   │  1. plan:  group the Ops into passes
   │  2. run:   each pass on CPU threads, or on the GPU (run_cuda / run_metal)
   ▼
ops.h  stage_pixel(...)   ← the same maths everywhere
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
struct Op { int code; float a, b, c, d; };
```
- `code` says **which** operation (for example `OP_BRIGHTEN`).
- `a, b, c, d` are its settings. Most operations use only `a` (brighten by `a`). `crop` uses all four: x, y, width, height.
- A pipeline is just a list of `Op`s.

## 4. The 26 operations, in 4 families

The family decides how an operation can be fused.

| Family | Operations | What each output pixel needs | Fusion |
|---|---|---|---|
| **Colour** | brighten, contrast, grayscale, invert, threshold, sepia, saturation, hue shift, channel red / green / blue, posterize, vignette | only **its own** pixel | any number fuse into one pass |
| **Neighbourhood** | box blur, gaussian blur, median, sharpen, edges (Sobel), emboss | the pixels **around** it | starts a new pass |
| **Geometry** | flip horizontal / vertical, rotate 90° CW / CCW, crop, resize | a pixel from **another place** | starts a new pass |
| **Whole image** | equalize, dither | the **whole image** first | runs on the CPU |

(Threshold is an extra 27th operation that wasn't in the original app.)

### Colour maths (`apply_op` in `ops.h`)

| Op | Maths per pixel |
|---|---|
| brighten(v) | `x + v` on r, g and b |
| contrast(k) | `(x − 128) × k + 128` |
| grayscale | `gray = 0.299·r + 0.587·g + 0.114·b` into all 3 channels |
| invert | `255 − x` |
| threshold(t) | `gray > t ? 255 : 0` |
| sepia | a fixed 3×3 mix of r, g, b that gives a brown tone |
| saturation(k) | `gray + (x − gray) × k`: 0 is gray, 1 is unchanged, above 1 is more colourful |
| hue_shift(deg) | rotates colours around the gray axis using `cos` and `sin` of the angle |
| channel_red / green / blue | keep one channel, set the other two to 0 |
| posterize(n) | round each channel to one of `n` levels |
| vignette(s) | darken by `1 − s × (distance from centre)² / 2` |

**`clamp255`:** a byte can only hold 0 to 255. Without a guard, 250 + 40 = 290 would wrap around to 34, turning a bright pixel almost black. `clamp255` keeps every result inside 0–255, so 290 becomes 255.

### Neighbourhood maths (`gather_pixel` in `ops.h`)
Each output pixel looks at a square of pixels around (x, y). Pixels past the edge are replaced by the nearest edge pixel (`read_pixel`).

| Op | How |
|---|---|
| box_blur(r) | average of the (2r+1)×(2r+1) square |
| gaussian_blur(r) | weighted average; the weights come from a row of Pascal's triangle (1 2 1, 1 4 6 4 1, …), so the centre counts most. Whole-number weights keep CPU and GPU exactly equal |
| median(r) | sort the square's values and take the middle one; this removes salt-and-pepper noise but keeps edges sharp |
| sharpen(k) | centre × (1 + 4k), minus k × each of the 4 direct neighbours |
| edges | Sobel: how fast brightness changes left↔right (`gx`) and up↔down (`gy`); result `|gx| + |gy|` |
| emboss | the 3×3 weights −2 −1 0 / −1 1 1 / 0 1 2, which make edges look raised |

### Geometry maths (also `gather_pixel`)
Each output pixel at (x, y) asks: **which input pixel lands here?**

| Op | Reads input pixel |
|---|---|
| flip_horizontal | (w − 1 − x, y) |
| flip_vertical | (x, h − 1 − y) |
| rotate_cw | (y, h − 1 − x); the output is h × w |
| rotate_ccw | (w − 1 − y, x); the output is h × w |
| crop(x0, y0, cw, ch) | (x + x0, y + y0); the box is trimmed to fit inside the image |
| resize(nw, nh) | the 4 nearest input pixels, blended by distance (**bilinear**) |

### Whole-image maths (`pixelforge.cpp`, CPU only)
- **equalize:** counts how many pixels have each value (a **histogram**), then spreads the values so all 0–255 are used. No pixel can change until **every** pixel has been counted.
- **dither(n):** rounds each channel to `n` levels and pushes the rounding error onto the next pixels (Floyd–Steinberg). Each pixel depends on the error from the one before it, so it can't be split across thousands of threads.

## 5. Planning passes (the fusion rule)

`plan_stages` in `pixelforge.cpp` walks the Op list once:
- A **colour** op joins the pass before it.
- A **neighbourhood**, **geometry** or **whole-image** op starts a new pass.

```
grayscale → gaussian_blur(2) → edges → threshold(60)

Pass 1: grayscale
Pass 2: gaussian_blur
Pass 3: edges + threshold           ← 2 ops, 1 pass
```

Each pass is a `Stage`:
```cpp
struct Stage {
    Op gather;              // the neighbourhood/geometry op that starts the pass (or OP_NONE)
    int first_op, op_count; // the colour ops fused onto the end of it
    int in_w, in_h;         // size going in
    int out_w, out_h;       // size coming out (rotate, crop and resize change it)
};
```

And **one function in `ops.h` runs a whole pass for one output pixel**. The CPU, CUDA and Metal all call it:

```cpp
Pixel stage_pixel(src, stage, ops, x, y) {
    Pixel p = gather_pixel(src, ...stage.gather..., x, y);   // read: itself, its neighbours, or a moved pixel
    for (each colour op in this stage)
        p = apply_op(p, op, x, y, ...);                       // every colour step, in fast local storage
    return p;                                                 // written ONCE
}
```

```
One op at a time:  memory → gray → memory → blur → memory → edges → memory → threshold → memory
PixelForge:        memory → gray → memory → blur → memory → edges + threshold → memory
```

Image operations do very little maths per pixel, so the slow part is **moving the image through memory**. Fusion removes the trips that aren't needed.

## 6. `pixelforge.cpp`: the library entry point

- **`plan_stages`:** turns the Op list into passes (above) and works out each pass's output size.
- **`run_cpu`:** runs the passes on the CPU using **every core**:
  - It starts one `std::thread` per core.
  - Thread `t` does rows `t`, `t + cores`, `t + 2·cores`, …
  - Every thread writes only its own rows, so threads never fight over the same pixel.
  - On a 12-core machine this is about 3.5–5.5× faster than one core. Memory speed, not core count, becomes the limit.
- **`equalize` and `dither`:** the two whole-image operations.
- **`pf_run(src, width, height, dst, ops, n_ops, use_gpu)`:** the function Python calls.
  1. Precomputes `cos` and `sin` for `hue_shift` once, so the GPU doesn't redo them for every pixel.
  2. Plans the passes.
  3. Runs them, sending each run of normal passes to the CPU or the GPU in one go, and each whole-image pass to the CPU.
  4. Writes the final image into `dst`.
- **`pf_plan(...)`:** the plan alone: how many passes and the output size, so Python can make the output array the right size.
- **`pf_backend()`:** `"cuda"` or `"metal"` only if that backend was built in **and** a GPU is really there (`cuda_ready` asks CUDA how many GPUs it sees; `metal_ready` asks for the Mac's GPU). Otherwise `"none"`.
- **`extern "C"`:** keeps these function names plain, so Python's `ctypes` can find them.
- **`#ifdef PF_CUDA` / `#ifdef PF_METAL`:** only the backend for your machine is compiled in. The Makefile sets these flags.

## 7. `cuda_backend.cu`: NVIDIA GPUs

A GPU runs thousands of small **threads** at once. Here, **one thread makes one output pixel**.

**The kernel `stage_kernel`:**
- Threads are launched in 16×16 **blocks**, so each thread gets an (x, y): `x = blockIdx.x * 16 + threadIdx.x`, and the same for y.
- `if (x >= s.out_w || y >= s.out_h) return;` makes the spare threads at the edges do nothing.
- Each thread calls `stage_pixel` and writes its one pixel.

**`run_cuda`, step by step:**
1. **Memory pool:** GPU memory is reserved (`cudaMalloc`) the first time and **kept** for later calls. It only grows if a bigger image comes along. Reserving GPU memory is slow, so this matters for small images.
2. Copy the image and the Op list to the GPU (`cudaMemcpy`, host → device).
3. Launch one kernel per pass. Two buffers take turns ("ping-pong"): pass 1 reads A and writes B, pass 2 reads B and writes A, and so on. **The image stays on the GPU between passes.**
4. Copy the final image back (device → host). This also waits for the GPU to finish.

**Build flags:**
- `-arch=native` compiles for whatever NVIDIA GPU is in the machine doing the build.
- `--fmad=false` stops the GPU from merging a multiply and an add into one less-rounded step. That keeps GPU pixels **exactly** equal to CPU pixels.

## 8. `metal_backend.mm`: Apple GPUs

The file is Objective-C++ (`.mm`), the language Apple's Metal API is written for. The idea is the same as CUDA.

**The first call sets everything up, and keeps it:**
1. `MTLCreateSystemDefaultDevice`: find the Mac's GPU.
2. Read `ops.h` as text and glue it to the kernel text (`kernel_source`).
3. `newLibraryWithSource`: compile it at runtime into Metal Shading Language for this GPU.
4. Create a **pipeline** (the compiled kernel, ready to run) and a **command queue** (the line where GPU work waits).

**Every call:**
1. Reuse two buffers (the memory pool), growing them if needed. On Apple chips the CPU and GPU share the same memory, so filling a buffer is a quick copy within RAM.
2. For each pass, encode: which kernel, which buffers, and a 2D grid of threads (one per output pixel). The buffers ping-pong like in CUDA.
3. `commit` sends all passes to the GPU at once, and `waitUntilCompleted` waits for them.
4. Copy the result out.

**Why `ops.h` compiles as Metal too:**
- Metal needs to know which memory a pointer points into. `PF_MEM` becomes `device` (GPU memory) under Metal, and nothing elsewhere.
- `PF_FN` becomes `__host__ __device__ inline` under CUDA (the function may run on CPU and GPU), and `inline` elsewhere.
- `#ifndef __METAL_VERSION__` skips `<cstdint>`, because Metal already knows `uint8_t`.
- `ops.h` uses no `std::` functions, no `long`, and no recursion, so it stays valid in all three languages.

## 9. `pixelforge.py`: the Python API

- **`Op`:** a `ctypes.Structure` with the same layout as the C++ `Op` (an `int` and 4 `float`s).
- **`OPERATIONS`:** every operation's name, family and default settings. The CLI and the browser app both build their menus from it.
- **Loading the library:** `libpixelforge.so` (Linux) or `libpixelforge.dylib` (Mac), from the same folder as `pixelforge.py`.
- **`Pipeline`:**
  - one method per operation (`brighten`, `gaussian_blur`, `crop`, …), each adding an `Op` and returning `self`, so calls chain
  - `then(name, *values)` adds an operation by its name, which the CLI and app use
  - `plan(width, height)` returns `(passes, out_width, out_height)`
  - `run(image, device="auto")` checks the image is `height × width × 3` `uint8`, makes an output array of the planned size, and calls `pf_run`. Your original image isn't changed. `"auto"` means the GPU if there is one, else the CPU; `"cpu"` and `"gpu"` force one.
- **`backend`:** `"cuda"`, `"metal"` or `"none"`, read once when the module loads.
- Settings that would break the maths are limited: blur radius 1–8, median radius 1–3, posterize and dither levels 2–256.

## 10. `cli.py`: the command-line tool

```bash
python3 cli.py photo.jpg out.png grayscale gaussian_blur:2 edges threshold:60
python3 cli.py photo.jpg small.png resize:640,640 contrast:1.2
python3 cli.py                      # lists every operation and its settings
```
Write each operation as `name` or `name:value,value`. The tool runs the pipeline on this machine's backend and saves the result:
```
4 ops -> 3 passes on cuda in 128.9 ms, saved 1920 x 1080 image to out.png
```
That time includes starting the GPU, which happens once per program. A program that keeps running, like the browser app, pays it only once.

## 11. The browser app (`app.py` + `app.html`)

```bash
python3 app.py          # then open http://localhost:8000
```

- **Left:** every operation, grouped by family, with a one-line note on how it fuses.
- **Middle:** your pipeline, drawn as **passes**, so you can see which operations were fused together. Change a setting or remove a step and it reruns by itself. The presets are *Wafer defects*, *AI preprocessing*, *Factory camera* and *Vintage photo*.
- **Right:** the image before and after (with a download link), plus bars for CPU, GPU one op at a time, and GPU fused, and whether the CPU and GPU pixels matched.
- **Sample wafer:** a made-up silicon wafer with a scratch and 3 particles, so the defect pipeline has something to find without any files.

How it works:
- `app.py` uses only Python's built-in `http.server`.
- Its routes:
  - `GET /`: the page
  - `GET /ops`: the operation list
  - `GET /sample`: the sample wafer
  - `POST /upload`: your photo
  - `POST /run`: run the pipeline
- The uploaded image stays in memory on the server, so each run only sends the short list of operations.

## 12. Build and run

The same two commands work on every machine:
```bash
make
python3 app.py          # then open http://localhost:8000
```

PixelForge picks the backend from **your** setup, in two steps:

| When | What is checked | Result |
|---|---|---|
| `make` (build time) | Is this a Mac? | builds the **Metal** version |
| | Else, is `nvcc` (the CUDA compiler) installed? | builds the **CUDA** version |
| | Else | builds the **CPU-only** version |
| `import pixelforge` (run time) | Does this machine actually have a usable GPU? | `pf.backend` is `"cuda"`, `"metal"` or `"none"` |

`run()` then uses the GPU when `pf.backend` isn't `"none"`, and every CPU core otherwise. So a CUDA build copied to a laptop with no NVIDIA GPU still works: it just runs on the CPU.

What each machine needs first:
- **Windows PC with NVIDIA:** work inside WSL2 Ubuntu with the CUDA toolkit installed, plus `sudo apt install build-essential python3-numpy python3-pil`. Open the app in your Windows browser.
- **Mac (Apple Silicon):** `xcode-select --install` and `pip3 install numpy pillow`.
- **Anything else:** a C++ compiler, `make`, NumPy and Pillow.

`make clean` deletes the built library.

## 13. Words you'll see

| Word | Meaning |
|---|---|
| kernel | a function that runs on the GPU, once per thread |
| thread / block | one GPU worker; threads are launched in groups called blocks (CUDA) or threadgroups (Metal) |
| host / device | the CPU and its memory / the GPU and its memory |
| pass / stage | one trip over the image: read every pixel it needs, write every output pixel once |
| fusion | doing several operations in one pass |
| gather | an output pixel reading from other input positions (neighbours, or a moved spot) |
| ping-pong buffers | two buffers that take turns being input and output between passes |
| memory pool | reserving memory once and reusing it, instead of asking for new memory every call |
| clamp | forcing a value back into the allowed range (0–255) |
| histogram | a count of how many pixels have each value |
| bilinear | blending the 4 nearest pixels by distance when resizing |
| shared library | compiled code other programs load at runtime (`.so` on Linux, `.dylib` on Mac) |
| ctypes | Python's built-in way to call C functions in a shared library |

## 14. What's next
- Test the Metal backend on a Mac.
- Fuse colour ops that come **before** a blur into the blur's pass too, using shared-memory tiles.
- Run equalize's histogram on the GPU with atomic counters.
- Keep images on the GPU between `run` calls, for video.
- Generate one specialised kernel per pipeline at runtime, instead of looping over an op list.
- Port the host side to Rust and package it for `pip install`.
