from argparse import Namespace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from utils.benchmark import benchmark
from utils.venturi import edge_detection, scharr_edges, video_info

ROOT = Path(__file__).resolve().parents[1]
SIZE = (96, 64)
FPS = 24


class VideoTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.workdir = Path(workspace.name)
        self.source = self.workdir / "input clip.mp4"
        self.output = self.workdir / "output clip.mp4"

    def write_clip(self):
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
        self.assertTrue(writer.isOpened())
        try:
            frame = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
            frame[1:32, :, 1] = 240
            writer.write(frame)
        finally:
            writer.release()

    def check_output(self):
        self.assertEqual(video_info(self.output), (1, SIZE, FPS))
        cap = cv2.VideoCapture(str(self.output))
        try:
            ok, frame = cap.read()
            self.assertTrue(ok)
        finally:
            cap.release()
        for row in (0, 1, 31, 32):
            self.assertGreater(frame[row, :, 1].mean(), 230)
        self.assertLess(frame[16, :, 1].mean(), 10)

    def test_scharr_uses_green_y_gradient_and_saturates_both_polarities(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        frame[:, 4:, 0] = 255
        frame[1:3, :, 1] = 16
        frame[5:7, :, 1] = 4
        expected = np.array([255, 255, 255, 255, 64, 64, 64, 64], dtype=np.uint8)
        np.testing.assert_array_equal(scharr_edges(frame), np.repeat(expected[:, None], 8, axis=1))

    def test_cpu_replaces_destination_with_valid_video(self):
        self.write_clip()
        self.output.write_bytes(b"old output")
        edge_detection(self.source, self.output)
        self.check_output()
        self.assertEqual(set(self.workdir.iterdir()), {self.source, self.output})

    def test_same_file_aliases_are_rejected(self):
        self.write_clip()
        symlink = self.workdir / "symlink.mp4"
        hardlink = self.workdir / "hardlink.mp4"
        symlink.symlink_to(self.source)
        hardlink.hardlink_to(self.source)
        original = self.source.read_bytes()
        for destination in (self.source, symlink, hardlink):
            with self.subTest(destination=destination), self.assertRaisesRegex(ValueError, "different files"):
                edge_detection(self.source, destination)
            self.assertEqual(self.source.read_bytes(), original)

    def test_writer_failure_preserves_destination(self):
        self.write_clip()
        self.output.write_bytes(b"old output")
        for opened in (False, True):
            with self.subTest(writer_opened=opened):
                writer = Mock()
                writer.isOpened.return_value = opened
                with patch("utils.venturi.cv2.VideoWriter", return_value=writer), self.assertRaises(ValueError):
                    edge_detection(self.source, self.output)
                writer.release.assert_called_once()
                self.assertEqual(self.output.read_bytes(), b"old output")
                self.assertEqual(set(self.workdir.iterdir()), {self.source, self.output})

    def test_invalid_source_preserves_destination(self):
        self.source.write_bytes(b"invalid video")
        self.output.write_bytes(b"old output")
        with self.assertRaises(ValueError):
            edge_detection(self.source, self.output)
        self.assertEqual(self.output.read_bytes(), b"old output")

    def test_wrapper_passes_paths_as_literal_arguments(self):
        binary = self.workdir / "venturi_processor"
        binary.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        binary.chmod(0o755)
        paths = ["input with spaces.mp4", 'output $name $(printf marker).mp4']
        result = subprocess.run(["bash", ROOT / "run.sh", *paths], cwd=self.workdir,
                                check=True, capture_output=True, text=True)
        self.assertEqual(result.stdout.splitlines(), paths)

    def test_synthetic_benchmark_leaves_existing_videos_alone(self):
        for name in ("bench_cpu.mp4", "bench_gpu.mp4"):
            (self.workdir / name).write_bytes(name.encode())
        report = self.workdir / "report.json"
        subprocess.run([sys.executable, ROOT / "utils/benchmark.py", "--synthetic",
                        "--runs", "1", "--warmup", "0", "--binary", self.workdir / "missing",
                        "--workdir", self.workdir, "--out", report], check=True, capture_output=True)
        result = json.loads(report.read_text())
        self.assertEqual(result["input"], "moving-green-band-v1")
        self.assertEqual(result["frames"], 48)
        self.assertEqual(result["source_fps"], 24)
        self.assertGreater(result["cpu"]["fps"], 0)
        self.assertIn("skipped", result["gpu"])
        for name in ("bench_cpu.mp4", "bench_gpu.mp4"):
            self.assertEqual((self.workdir / name).read_bytes(), name.encode())
        self.assertEqual(len(list(self.workdir.iterdir())), 3)

    def test_benchmark_compares_outputs_and_rejects_unreadable_gpu_video(self):
        self.write_clip()
        binary = self.workdir / "processor"
        binary.write_text('#!/bin/bash\ncp -- "${2%/*}/cpu.mp4" "$2"\n')
        binary.chmod(0o755)
        args = Namespace(input_video=self.source, synthetic=False, workdir=self.workdir,
                         binary=binary, runs=1, warmup=0)

        with patch("utils.benchmark.gpu_available", return_value=True):
            result = benchmark(args)
            self.assertEqual(result["gpu"]["mean_absolute_pixel_error"], 0)
            binary.write_text("#!/bin/bash\nexit 0\n")
            with self.assertRaisesRegex(ValueError, "Cannot read"):
                benchmark(args)

    @unittest.skipUnless(os.environ.get("VENTURI_TEST_GPU") == "1", "requires NVIDIA hardware and a CUDA build")
    def test_gpu_matches_cpu_including_frame_borders(self):
        self.write_clip()
        command = [ROOT / "venturi_processor"]
        if os.environ.get("VENTURI_TEST_MEMCHECK") == "1":
            command = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1", *command]
        subprocess.run([*command, self.source, self.output], check=True)
        self.check_output()
        reference = self.workdir / "reference.mp4"
        edge_detection(self.source, reference)
        cpu, gpu = cv2.VideoCapture(str(reference)), cv2.VideoCapture(str(self.output))
        try:
            cpu_ok, cpu_frame = cpu.read()
            gpu_ok, gpu_frame = gpu.read()
            self.assertTrue(cpu_ok and gpu_ok)
            self.assertLessEqual(cv2.norm(cpu_frame, gpu_frame, cv2.NORM_INF), 12)
        finally:
            cpu.release()
            gpu.release()

        original = self.source.read_bytes()
        alias = self.workdir / "alias.mp4"
        alias.hardlink_to(self.source)
        result = subprocess.run([ROOT / "venturi_processor", self.source, alias], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("different files", result.stderr)
        self.assertEqual(self.source.read_bytes(), original)
