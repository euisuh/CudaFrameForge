"""Wall-clock benchmark: CPU reference (utils/venturi.py) vs the CUDA binary.

Usage (from the repo root, after `make build` on a machine with an NVIDIA GPU):
    python utils/benchmark.py data/video.mp4 --runs 3

Writes results/benchmark.json. The GPU entry is recorded as skipped if the
binary or an NVIDIA GPU is missing. Times include video decode and encode, and
the two implementations are not byte-identical (CPU: grayscale Scharr; GPU:
green channel Scharr), so treat the ratio as an end-to-end pipeline comparison.
"""
import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from venturi import edge_detection  # noqa: E402


def timed(fn, runs, warmup):
    # Untimed warm-up runs absorb one-off costs (disk cache, first CUDA/NPP init
    # and JIT) that would otherwise inflate the first timed run and the mean.
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def summarize(times, frames):
    mean = statistics.mean(times)
    return {"seconds": times, "mean_seconds": mean, "fps": frames / mean}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input_video")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1, help="untimed runs before timing")
    p.add_argument("--binary", default="./venturi_processor")
    p.add_argument("--out", default="results/benchmark.json")
    p.add_argument("--workdir", default="results", help="where per-run output videos are written")
    args = p.parse_args()
    if args.runs < 1 or args.warmup < 0:
        p.error("--runs must be >= 1 and --warmup >= 0")

    cap = cv2.VideoCapture(args.input_video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.input_video}")
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    # CAP_PROP_FRAME_COUNT is container metadata and can be 0 or wrong; count by
    # decoding so fps is computed from the frames actually processed.
    frames = 0
    while cap.grab():
        frames += 1
    if frames == 0:
        sys.exit(f"no frames decoded from {args.input_video}")
    cap.release()

    os.makedirs(args.workdir, exist_ok=True)
    cpu_out = os.path.join(args.workdir, "bench_cpu.mp4")
    gpu_out = os.path.join(args.workdir, "bench_gpu.mp4")

    result = {
        "input": args.input_video,
        "frames": frames,
        "frame_size": size,
        "runs": args.runs,
        "warmup_runs": args.warmup,
        "machine": platform.platform(),
        "opencv": cv2.__version__,
    }
    result["cpu"] = summarize(timed(lambda: edge_detection(args.input_video, cpu_out), args.runs, args.warmup), frames)

    if not os.path.exists(args.binary):
        result["gpu"] = {"skipped": f"binary {args.binary} not found (run `make build`)"}
    elif not shutil.which("nvidia-smi"):
        result["gpu"] = {"skipped": "nvidia-smi not found (no NVIDIA GPU/driver)"}
    else:
        def run_gpu():
            subprocess.run([args.binary, args.input_video, gpu_out], check=True, stdout=subprocess.DEVNULL)
        result["gpu"] = summarize(timed(run_gpu, args.runs, args.warmup), frames)
        result["cpu_over_gpu_time_ratio"] = result["cpu"]["mean_seconds"] / result["gpu"]["mean_seconds"]

    for f in (cpu_out, gpu_out):
        if os.path.exists(f):
            os.remove(f)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
