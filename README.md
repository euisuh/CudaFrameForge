# CudaFrameForge

> Early project (2024): course submission for CUDA at Scale for the Enterprise (CUDA + NPP edge detection on video). Kept for reference.

[![Build and tests](https://github.com/euisuh/CudaFrameForge/actions/workflows/static-checks.yml/badge.svg)](https://github.com/euisuh/CudaFrameForge/actions/workflows/static-checks.yml)

CudaFrameForge is a CUDA C++ video-processing pipeline that applies horizontal
Scharr edge detection to video frames. It combines OpenCV for video I/O with the
CUDA Runtime API and NVIDIA Performance Primitives (NPP) for GPU memory
management and filtering.

Euisuh Jeong built this project as a submission for the *CUDA at Scale for the
Enterprise* course. The repository demonstrates practical computer-vision
pipeline design, pitched GPU memory, 2D host/device transfers, and frame-by-frame
video encoding.

## Demo

| Input | GPU-processed output |
| --- | --- |
| [![Input video excerpt](data/input.gif)](https://youtu.be/3P1CnWI62Ik) | [![Scharr edge output](data/output.gif)](https://youtu.be/Grudv6hwyBQ) |

The output highlights horizontal edges in the input frame's green channel. Full videos: [input](https://youtu.be/3P1CnWI62Ik) and
[output](https://youtu.be/Grudv6hwyBQ).

The repository history contains several earlier versions of the demo GIFs, so a full clone is much larger than the checkout (about 120 MB on GitHub versus about 18 MB of current GIFs); `--depth 1` avoids it.

No throughput, latency, or speedup claims are included: the benchmark below is
provided but has not been run on a GPU, so there are no recorded results.

## Architecture

```text
Input video
    │
    ▼
OpenCV VideoCapture ──► green channel converted to 32-bit float
    │
    ▼
cudaMallocPitch + cudaMemcpy2D ──► pitched GPU buffer
    │
    ▼
NPP horizontal Scharr filter with replicated borders
    │
    ▼
cudaMemcpy2D ──► absolute magnitude clipped to 8 bits ──► OpenCV VideoWriter
```

The processor reuses two pitched GPU buffers across frames. CUDA uses an
application-managed NPP stream context and the border-aware Scharr API. The CPU
reference uses the same y-axis derivative, replicated borders and saturating
absolute-value conversion.
[NVIDIA NPP filter documentation](https://docs.nvidia.com/cuda/npp/image_filtering_functions.html#filterscharrhorizborder)

## Requirements

- NVIDIA GPU with a CUDA-capable driver
- CUDA Toolkit with `nvcc` and NPP (CI build matrix targets 12.8 and 13.0)
- OpenCV 4 development libraries discoverable through `pkg-config`
- GNU Make and a C++17-compatible Linux CUDA toolchain

Example package setup on Ubuntu (CUDA Toolkit installation varies by GPU,
driver, and distribution):

```bash
sudo apt-get update
sudo apt-get install build-essential pkg-config libopencv-dev
nvcc --version
pkg-config --modversion opencv4
```

## Build and run

```bash
git clone --depth 1 https://github.com/euisuh/CudaFrameForge.git
cd CudaFrameForge
make build
```

Process a local video from the repository root:

```bash
./run.sh "/path/to/input clip.mp4" "/path/to/output clip.mp4"
```

You can invoke `./venturi_processor` with the same two paths. Both CUDA and CPU
processors write grayscale MP4V at the input dimensions and frame rate. They
reject input/output aliases, including symbolic and hard links, and atomically
replace the destination only after decoding and validating the completed video.
The output contains video frames only. `make clean` removes the executable.

## Benchmark

Install the Python dependencies and run the standard clip or provide your own:

```bash
python3 -m pip install opencv-python-headless numpy
python3 utils/benchmark.py --synthetic --runs 3
python3 utils/benchmark.py "/path/to/input clip.mp4" --runs 3
```

`--synthetic` generates **moving-green-band-v1**, a 48-frame, 320 × 180 clip at
24 FPS. The band exercises both edge polarities and touches the image borders.
The pattern is fixed, and encoded bytes can vary with the local codec.

The JSON report at `results/benchmark.json` records machine and OpenCV versions,
source dimensions and FPS, per-run seconds, mean seconds and throughput.
With a built binary and an NVIDIA GPU visible to `nvidia-smi`, it also records
the CPU/GPU wall-clock ratio and decoded pixel mean absolute error
(green channel, 0–255, where zero means the decoded outputs match).
Timing includes decode, encode and output validation, plus process launch and
CUDA initialization for each GPU run. By default each backend gets one untimed
warm-up. Output videos live in a private temporary directory per invocation.

## Checks

```bash
make lint                          # Bash syntax, ShellCheck, Python compilation
make test                          # CPU tests and synthetic benchmark smoke test
make build                         # requires CUDA Toolkit and OpenCV development libraries
VENTURI_TEST_GPU=1 make test       # also compares CUDA and CPU frames
VENTURI_TEST_GPU=1 VENTURI_TEST_MEMCHECK=1 make test
```

The last command runs the GPU test under Compute Sanitizer and fails on a
reported memory error. CI runs the CPU tests and compiles in CUDA 12.8 and 13.0
containers without GPU access.

## Project structure

```text
.
├── src/
│   ├── venturi_processor.cu  # CUDA/OpenCV processing pipeline and CLI
│   └── venturi_processor.h   # OpenCV, CUDA Runtime, and NPP includes
├── data/
│   ├── input.gif             # Input demo excerpt
│   └── output.gif            # Processed demo excerpt
├── utils/
│   ├── venturi.py            # CPU/OpenCV reference implementation
│   ├── benchmark.py          # CPU vs GPU wall-clock benchmark
│   ├── compress.py           # ffmpeg-based video compression helper
│   └── createGif.py          # MoviePy demo GIF generator
├── Makefile
└── run.sh
```

## Author contribution

Euisuh Jeong authored the CUDA/NPP frame-processing implementation, OpenCV
video pipeline, build/run tooling, CPU reference script, and demo-media
utilities in this repository.

## Limitations

- CUDA runtime tests require NVIDIA hardware.
- The filter operates on the green channel and detects horizontal edges.
- Output depends on local MP4V codec support.
- Demo GIFs predate the current filter pipeline.
- `utils/compress.py` and `utils/createGif.py` have the demo video paths
  hard-coded; edit them before running. The source videos are not in the repo.

## License

MIT. See [`LICENSE`](LICENSE).
