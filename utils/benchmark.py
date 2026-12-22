"""Benchmark the OpenCV CPU reference and CUDA video processor."""
import argparse
import csv
import json
import os
import platform
import shutil
import statistics
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np

if __package__:
    from .venturi import edge_detection, open_video, reject_same_file, video_info
else:
    from venturi import edge_detection, open_video, reject_same_file, video_info

DEFAULT_BINARY = Path(__file__).resolve().parents[1] / "venturi_processor"


def timed(fn, runs, warmup, *, validate=None):
    # Untimed warm-up runs absorb one-off costs (disk cache, first CUDA/NPP init
    # and JIT) that would otherwise inflate the first timed run and the mean.
    for _ in range(warmup):
        fn()
        if validate is not None:
            validate()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - t0
        if validate is not None:
            validate()
        times.append(elapsed)
    return times


def summarize(times, frames):
    mean = statistics.mean(times)
    return {"seconds": times, "mean_seconds": mean, "fps": frames / mean}


SYNTHETIC_DATASET = "moving-green-band-v1"
HD_DATASET = "moving-green-band-1080p-v1"


def write_synthetic(path, hd=False):
    scale = 6 if hd else 1
    width, height = 320 * scale, 180 * scale
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (width, height))
    try:
        if not writer.isOpened():
            raise ValueError("Cannot open the synthetic video writer.")
        for index in range(48):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            top = index * 3 * scale
            frame[top:top + 32 * scale, :, 1] = 224
            writer.write(frame)
    finally:
        writer.release()
    video_info(path, (48, (width, height), 24))


def mean_absolute_error(cpu_path, gpu_path, frames):
    with open_video(cpu_path) as (_, cpu), open_video(gpu_path) as (_, gpu):
        error = 0.0
        for reference, actual in zip(cpu, gpu, strict=True):
            if reference.shape != actual.shape:
                raise ValueError("Cannot compare decoded CPU and GPU frames.")
            error += cv2.mean(cv2.absdiff(reference, actual))[1]
        return error / frames


def gpu_inventory():
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    probe = subprocess.run([smi, "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        return []
    devices = []
    for row in csv.reader(probe.stdout.splitlines(), skipinitialspace=True):
        if len(row) == 3 and row[0].isdigit():
            index, name, driver = row
            devices.append({"index": int(index), "name": name.strip(), "driver_version": driver.strip()})
    return devices


def benchmark(args):
    with TemporaryDirectory(prefix="venturi-benchmark-", dir=args.workdir) as directory:
        workspace = Path(directory)
        source = args.input_video or workspace / "synthetic.mp4"
        hd = args.synthetic_hd
        if args.synthetic or hd:
            write_synthetic(source, hd)

        expected = video_info(source)
        frames, size, fps = expected
        cpu_out, gpu_out = workspace / "cpu.mp4", workspace / "gpu.mp4"
        result = {
            "input": str(source) if args.input_video else (HD_DATASET if hd else SYNTHETIC_DATASET),
            "frames": frames,
            "frame_size": size,
            "source_fps": fps,
            "runs": args.runs,
            "warmup_runs": args.warmup,
            "machine": platform.platform(),
            "opencv": cv2.__version__,
        }
        result["cpu"] = summarize(timed(lambda: edge_detection(source, cpu_out),
                                        args.runs, args.warmup), frames)
        if not args.binary.is_file():
            result["gpu"] = {"skipped": f"binary {args.binary} not found (run make build)"}
        elif not (devices := gpu_inventory()):
            result["gpu"] = {"skipped": "no NVIDIA GPU detected by nvidia-smi"}
        else:
            def run_gpu():
                gpu_out.unlink(missing_ok=True)
                subprocess.run([args.binary.resolve(), source, gpu_out], check=True,
                               stdout=subprocess.DEVNULL)

            def validate_gpu():
                if not gpu_out.is_file() or not gpu_out.stat().st_size:
                    raise ValueError("Cannot read fresh GPU benchmark output.")
                video_info(gpu_out, expected)

            result["gpu"] = summarize(timed(run_gpu, args.runs, args.warmup, validate=validate_gpu), frames)
            result["gpu"]["host_devices"] = devices
            result["cpu_over_gpu_time_ratio"] = result["cpu"]["mean_seconds"] / result["gpu"]["mean_seconds"]
            result["gpu"]["mean_absolute_pixel_error"] = mean_absolute_error(cpu_out, gpu_out, frames)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("input_video", nargs="?", type=Path)
    source.add_argument("--synthetic", action="store_true", help="generate a standard 48-frame clip")
    source.add_argument("--synthetic-hd", action="store_true", help="generate the 1080p reference clip")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1, help="untimed runs before timing")
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    parser.add_argument("--workdir", type=Path, default=Path("results"), help="parent for temporary videos")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be >= 1 and --warmup >= 0")

    try:
        if args.input_video:
            reject_same_file(args.input_video, args.out)
        args.workdir.mkdir(parents=True, exist_ok=True)
        report = json.dumps(benchmark(args), indent=2)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".venturi-report-", dir=args.out.parent) as directory:
            temporary = Path(directory) / "benchmark.json"
            temporary.write_text(report + "\n", encoding="utf-8")
            if args.input_video:
                reject_same_file(args.input_video, args.out)
            os.replace(temporary, args.out)
    except (ValueError, OSError, cv2.error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(report)


if __name__ == "__main__":
    main()
