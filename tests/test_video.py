from argparse import Namespace
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from utils.benchmark import DEFAULT_BINARY, benchmark, gpu_inventory, mean_absolute_error, timed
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

    def write_clip(self, codec="mp4v", fps=FPS, size=SIZE, frames=1, level=240):
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*codec), fps, size)
        self.assertTrue(writer.isOpened())
        try:
            for index in range(frames):
                frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
                frame[1 + index:32 + index, :, 1] = level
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

    def test_cpu_publishes_private_output(self):
        self.write_clip()
        self.output.touch(mode=0o600)
        replace = os.replace

        def check_before_publish(source, destination):
            self.assertEqual(stat.S_IMODE(source.stat().st_mode), 0o600)
            replace(source, destination)

        previous_umask = os.umask(0o022)
        try:
            with patch("utils.venturi.os.replace", side_effect=check_before_publish) as publish:
                edge_detection(self.source, self.output)
        finally:
            os.umask(previous_umask)
        publish.assert_called_once()
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o600)

    def test_decoder_uses_validated_input_after_path_replacement(self):
        self.write_clip()
        replacement = self.workdir / "replacement"
        replacement.write_bytes(b"invalid video")
        capture = cv2.VideoCapture

        def swap_source(*args):
            replacement.replace(self.source)
            return capture(*args)

        with patch("utils.venturi.cv2.VideoCapture", side_effect=swap_source):
            self.assertEqual(video_info(self.source), (1, SIZE, FPS))
        self.assertEqual(self.source.read_bytes(), b"invalid video")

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

    def write_concat_manifest(self):
        self.source = self.workdir / "clip.mp4"
        self.write_clip()
        manifest = self.workdir / "manifest.mp4"
        manifest.write_text(f"ffconcat version 1.0\nfile '{self.source.name}'\n")
        return manifest

    def test_concat_manifest_disguised_as_mp4_is_rejected(self):
        manifest = self.write_concat_manifest()
        self.output.write_bytes(b"old output")
        with patch.dict(os.environ, {"OPENCV_FFMPEG_CAPTURE_OPTIONS": "input_format;concat"}):
            with self.assertRaisesRegex(ValueError, "Cannot read"):
                edge_detection(manifest, self.output)
            self.assertEqual(os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"], "input_format;concat")
        self.assertEqual(self.output.read_bytes(), b"old output")

    @unittest.skipUnless(DEFAULT_BINARY.is_file(), "requires a CUDA build, no GPU needed")
    def test_cuda_cli_rejects_manifest_and_playlist_output(self):
        manifest = self.write_concat_manifest()
        playlist = self.workdir / "output.m3u8"
        for source, destination, error in (
            (manifest, self.output, "Failed to open the source video"),
            (self.source, playlist, "Output path must end in .mp4"),
        ):
            with self.subTest(source=source, destination=destination):
                destination.write_bytes(b"old output")
                run = subprocess.run([DEFAULT_BINARY, source, destination], capture_output=True,
                                     text=True, env={**os.environ, "OPENCV_FFMPEG_CAPTURE_OPTIONS": "input_format;concat"})
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(error, run.stderr)
                self.assertEqual(destination.read_bytes(), b"old output")
        self.assertEqual(set(self.workdir.iterdir()), {manifest, self.source, self.output, playlist})

    @unittest.skipUnless(DEFAULT_BINARY.is_file(), "requires a CUDA build, no GPU needed")
    def test_cuda_cli_checks_open_file_type_and_size(self):
        fifo = self.workdir / "input.fifo"
        os.mkfifo(fifo)
        with self.source.open("wb") as source:
            source.truncate(1024 ** 3 + 1)
        self.output.write_bytes(b"old output")
        for source, error in ((fifo, "regular local file"), (self.source, "file size limit")):
            with self.subTest(source=source):
                run = subprocess.run([DEFAULT_BINARY, source, self.output], capture_output=True,
                                     text=True, timeout=10)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(error, run.stderr)
                self.assertEqual(self.output.read_bytes(), b"old output")

    def test_non_mp4_output_is_rejected_before_opening_input(self):
        playlist = self.workdir / "output.m3u8"
        playlist.write_bytes(b"old output")
        with patch("utils.venturi.os.open") as open_input:
            with self.assertRaisesRegex(ValueError, r"\.mp4"):
                edge_detection(self.source, playlist)
            open_input.assert_not_called()
        self.assertEqual(set(self.workdir.iterdir()), {playlist})
        self.assertEqual(playlist.read_bytes(), b"old output")

    def write_truncated_clip(self):
        source = self.workdir / "truncated.avi"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
        self.assertTrue(writer.isOpened())
        try:
            for index in range(48):
                writer.write(np.full((SIZE[1], SIZE[0], 3), index, dtype=np.uint8))
        finally:
            writer.release()
        data = source.read_bytes()
        chunk = data.index(b"movi") + 4
        length = int.from_bytes(data[chunk + 4:chunk + 8], "little")
        source.write_bytes(data[:chunk + 8 + length + length % 2])
        return source

    def test_truncated_source_preserves_destination(self):
        source = self.write_truncated_clip()
        self.output.write_bytes(b"old output")
        with self.assertRaisesRegex(ValueError, "decoded 1 of 48 frames"):
            edge_detection(source, self.output)
        self.assertEqual(self.output.read_bytes(), b"old output")
        with self.assertRaisesRegex(ValueError, "decoded 1 of 48 frames"):
            video_info(source)

    def test_non_regular_input_never_reaches_decoder(self):
        os.mkfifo(self.source)
        with patch("utils.venturi.cv2.VideoCapture") as capture:
            with self.assertRaisesRegex(ValueError, "regular local file"):
                edge_detection(self.source, self.output)
            capture.assert_not_called()

    def test_declared_file_size_is_bounded_before_opening(self):
        self.write_clip()
        with patch("utils.venturi.MAX_BYTES", 1), patch("utils.venturi.cv2.VideoCapture") as capture:
            with self.assertRaisesRegex(ValueError, "file size limit"):
                video_info(self.source)
            capture.assert_not_called()

    def test_opencv_with_broken_capture_options_is_rejected(self):
        self.source.touch()
        with patch.object(cv2, "__version__", "4.11.0"), patch("utils.venturi.cv2.VideoCapture") as capture:
            with self.assertRaisesRegex(ValueError, "OpenCV 4.11 ignores FFmpeg capture options"):
                video_info(self.source)
            capture.assert_not_called()

    def test_processing_budget_applies_with_unknown_frame_count(self):
        self.source.touch()
        capture = Mock()
        capture.get.side_effect = {
            cv2.CAP_PROP_FRAME_COUNT: 0.0, cv2.CAP_PROP_FPS: FPS,
            cv2.CAP_PROP_FRAME_WIDTH: SIZE[0], cv2.CAP_PROP_FRAME_HEIGHT: SIZE[1],
        }.get
        capture.read.return_value = (True, np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8))
        with patch("utils.venturi.MAX_FRAMES", 1), patch("utils.venturi.cv2.VideoCapture", return_value=capture):
            with self.assertRaisesRegex(ValueError, "processing limit"):
                video_info(self.source)
        self.assertEqual(capture.read.call_count, 2)
        capture.release.assert_called_once()

    def test_odd_dimensions_are_rejected_before_decoding(self):
        self.source.touch()
        for width, height in ((95, 64), (96, 63)):
            with self.subTest(width=width, height=height):
                capture = Mock()
                capture.get.side_effect = {
                    cv2.CAP_PROP_FPS: FPS, cv2.CAP_PROP_FRAME_WIDTH: width,
                    cv2.CAP_PROP_FRAME_HEIGHT: height,
                }.get
                with patch("utils.venturi.cv2.VideoCapture", return_value=capture):
                    with self.assertRaisesRegex(ValueError, "must be even"):
                        edge_detection(self.source, self.output)
                capture.read.assert_not_called()
                capture.release.assert_called_once()
        self.assertFalse(self.output.exists())

    def test_corpus_fractional_fps_avi(self):
        self.source = self.workdir / "fractional fps.avi"
        size, fps, frames = (94, 62), 30000 / 1001, 3
        self.write_clip("MJPG", fps, size, frames)
        edge_detection(self.source, self.output)
        count, decoded_size, decoded_fps = video_info(self.output)
        self.assertEqual((count, decoded_size), (frames, size))
        self.assertAlmostEqual(decoded_fps, fps, delta=0.01)
        if os.environ.get("VENTURI_TEST_GPU") == "1":
            gpu_output = self.workdir / "gpu.mp4"
            subprocess.run([DEFAULT_BINARY, self.source, gpu_output], check=True)
            video_info(gpu_output, (count, decoded_size, decoded_fps))
            self.assertLessEqual(mean_absolute_error(self.output, gpu_output, frames), 2)

    def test_corpus_low_contrast_lossless_avi(self):
        self.source = self.workdir / "low contrast.avi"
        size, frames = (98, 66), 4
        self.write_clip("FFV1", FPS, size, frames, level=8)
        edge_detection(self.source, self.output)
        expected = (frames, size, FPS)
        video_info(self.output, expected)
        capture = cv2.VideoCapture(str(self.output))
        try:
            ok, frame = capture.read()
            self.assertTrue(ok)
            for row in (0, 1, 31, 32):
                self.assertAlmostEqual(frame[row, :, 1].mean(), 128, delta=10)
            self.assertLess(frame[16, :, 1].mean(), 10)
        finally:
            capture.release()
        if os.environ.get("VENTURI_TEST_GPU") == "1":
            gpu_output = self.workdir / "gpu.mp4"
            gpu_output.touch(mode=0o600)
            subprocess.run([DEFAULT_BINARY, self.source, gpu_output], check=True)
            self.assertEqual(stat.S_IMODE(gpu_output.stat().st_mode), 0o600)
            video_info(gpu_output, expected)
            self.assertLessEqual(mean_absolute_error(self.output, gpu_output, frames), 2)

    def test_wrapper_passes_paths_as_literal_arguments(self):
        checkout = self.workdir / "checkout with spaces"
        checkout.mkdir()
        wrapper = checkout / "run.sh"
        wrapper.write_bytes((ROOT / "run.sh").read_bytes())
        binary = checkout / "venturi_processor"
        binary.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        binary.chmod(0o755)
        decoy = self.workdir / binary.name
        decoy.write_text("#!/bin/bash\nexit 99\n")
        decoy.chmod(0o755)
        paths = ["input with spaces.mp4", 'output $name $(printf marker).mp4']
        result = subprocess.run(["bash", wrapper, *paths], cwd=self.workdir,
                                check=True, capture_output=True, text=True)
        self.assertEqual(result.stdout.splitlines(), paths)
        self.assertEqual(DEFAULT_BINARY, ROOT / binary.name)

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
                         synthetic_hd=False, binary=binary, runs=1, warmup=0)

        devices = [{"index": 0, "name": "Test GPU", "driver_version": "123.45"}]
        with patch("utils.benchmark.gpu_inventory", return_value=devices):
            result = benchmark(args)
            self.assertEqual(result["gpu"]["mean_absolute_pixel_error"], 0)
            self.assertEqual(result["gpu"]["host_devices"], devices)
            binary.write_text("#!/bin/bash\nexit 0\n")
            with self.assertRaisesRegex(ValueError, "Cannot read"):
                benchmark(args)
            binary.write_text(
                '#!/bin/bash\nmarker="${2%/*}/warmup-done"\n'
                'if [[ ! -e "$marker" ]]; then\n'
                '  cp -- "${2%/*}/cpu.mp4" "$2" && touch "$marker"\n'
                'fi\n'
            )
            args.warmup = 1
            with self.assertRaisesRegex(ValueError, "Cannot read fresh GPU benchmark output"):
                benchmark(args)

    def test_benchmark_rejects_garbage_before_a_later_valid_gpu_run(self):
        self.write_clip()
        binary = self.workdir / "processor"
        binary.write_text(
            '#!/bin/bash\nmarker="${2%/*}/first-run"\n'
            'if [[ -e "$marker" ]]; then\n'
            '  cp -- "${2%/*}/cpu.mp4" "$2"\n'
            'else\n'
            '  printf garbage > "$2" && touch "$marker"\n'
            'fi\n'
        )
        binary.chmod(0o755)
        args = Namespace(input_video=self.source, synthetic=False, workdir=self.workdir,
                         synthetic_hd=False, binary=binary, runs=2, warmup=0)
        with patch("utils.benchmark.gpu_inventory", return_value=[{"index": 0}]):
            for warmup in (0, 1):
                args.warmup = warmup
                with self.subTest(warmup=warmup), self.assertRaisesRegex(ValueError, "Cannot read"):
                    benchmark(args)

    def test_benchmark_validation_runs_outside_timing_interval(self):
        events = []
        clock = iter((10, 12, 100, 103))

        def tick():
            events.append("clock")
            return next(clock)

        with patch("utils.benchmark.time.perf_counter", side_effect=tick):
            durations = timed(lambda: events.append("run"), 2, 1,
                              validate=lambda: events.append("validate"))
        self.assertEqual(durations, [2, 3])
        self.assertEqual(events, ["run", "validate", "clock", "run", "clock", "validate",
                                  "clock", "run", "clock", "validate"])

    def test_gpu_inventory_parses_multiple_cards(self):
        probe = subprocess.CompletedProcess([], 0, "0, GPU A, 123.45\n1, GPU B, 123.45\n")
        with patch("utils.benchmark.shutil.which", return_value="/test/nvidia-smi"):
            with patch("utils.benchmark.subprocess.run", return_value=probe):
                self.assertEqual(gpu_inventory(), [
                    {"index": 0, "name": "GPU A", "driver_version": "123.45"},
                    {"index": 1, "name": "GPU B", "driver_version": "123.45"},
                ])

    def test_hd_benchmark_reports_reference_workload(self):
        args = Namespace(input_video=None, synthetic=False, workdir=self.workdir,
                         synthetic_hd=True, binary=self.workdir / "missing", runs=1, warmup=0)
        result = benchmark(args)
        self.assertEqual(result["input"], "moving-green-band-1080p-v1")
        self.assertEqual((result["frames"], result["frame_size"], result["source_fps"]),
                         (48, (1920, 1080), 24))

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

        self.output.write_bytes(b"old output")
        result = subprocess.run([*command, self.write_truncated_clip(), self.output],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("decoded 1 of 48 frames", result.stderr)
        self.assertEqual(self.output.read_bytes(), b"old output")
