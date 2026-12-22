import argparse
from contextlib import contextmanager
from itertools import chain
import math
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from threading import Lock

import cv2

MAX_BYTES = 1024 ** 3
MAX_SIDE = 4096
MAX_FRAME_PIXELS = 4096 * 2160
MAX_FRAMES = 18_000
MAX_TOTAL_PIXELS = 10_000_000_000
CAPTURE_OPTIONS = "format_whitelist;mov,avi|protocol_whitelist;file|enable_drefs;0"
_capture_lock = Lock()


def reject_same_file(source, destination, *, source_stat=None):
    try:
        destination_stat = destination.stat()
        if source_stat is None:
            source_stat = source.stat()
    except FileNotFoundError:
        return
    if os.path.samestat(source_stat, destination_stat):
        raise ValueError("Input and output must be different files.")


def scharr_edges(frame):
    green = cv2.extractChannel(frame, 1)
    response = cv2.Scharr(green, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_REPLICATE)
    return cv2.convertScaleAbs(response)


@contextmanager
def _open_input(path):
    path = Path(path).absolute()
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError as error:
        raise ValueError(f"Cannot read video: {path}: {error.strerror}") from error
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"Cannot read video; input must be a regular local file: {path}")
        if metadata.st_size > MAX_BYTES:
            raise ValueError(f"Video exceeds the file size limit: {path}")
        fd_directory = "/proc/self/fd" if sys.platform == "linux" else "/dev/fd"
        yield f"{fd_directory}/{fd}", metadata
    finally:
        os.close(fd)


@contextmanager
def open_video(path):
    with _open_input(path) as (fd_path, _), _decode_video(path, fd_path) as video:
        yield video


@contextmanager
def _decode_video(path, fd_path):
    if cv2.__version__.startswith("4.11."):
        raise ValueError("OpenCV 4.11 ignores FFmpeg capture options. Use OpenCV 4.12 or newer.")
    # OpenCV only accepts FFmpeg demuxer options through the process environment.
    options_key = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    with _capture_lock:
        previous = os.environ.get(options_key)
        os.environ[options_key] = CAPTURE_OPTIONS
        try:
            capture = cv2.VideoCapture(fd_path, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10_000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10_000,
            ])
        finally:
            if previous is None:
                del os.environ[options_key]
            else:
                os.environ[options_key] = previous
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video or frame rate: {path}")
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        check_dimensions(width, height)
        declared = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if declared > MAX_FRAMES or declared * width * height > MAX_TOTAL_PIXELS:
            raise ValueError(f"Video exceeds the processing limit: {path}")
        yield fps, read_frames(capture, declared, path)
    finally:
        capture.release()


def check_dimensions(width, height):
    if not (0 < width <= MAX_SIDE and 0 < height <= MAX_SIDE and width * height <= MAX_FRAME_PIXELS):
        raise ValueError("Video exceeds the frame dimensions limit or has invalid dimensions.")
    if width % 2 or height % 2:
        raise ValueError("Video width and height must be even for MP4 encoding.")


def read_frames(capture, declared, path):
    count = 0
    size = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        width, height = frame.shape[1::-1]
        check_dimensions(width, height)
        if size is not None and size != (width, height):
            raise ValueError(f"Unexpected frame dimensions: {path}")
        size = width, height
        count += 1
        if count > MAX_FRAMES or count * width * height > MAX_TOTAL_PIXELS:
            raise ValueError(f"Video exceeds the processing limit: {path}")
        yield frame
    if count < declared and math.isfinite(declared) and declared.is_integer():
        raise ValueError(f"Video ended early: decoded {count} of {int(declared)} frames: {path}")
    if not count:
        raise ValueError(f"No frames decoded: {path}")


def video_info(path, expected=None):
    with open_video(path) as (fps, frames):
        for count, frame in enumerate(frames, 1):
            size = frame.shape[1::-1]
        if expected is not None:
            expected_count, expected_size, expected_fps = expected
            if count != expected_count or size != expected_size or abs(fps - expected_fps) > 0.01:
                raise ValueError(f"Output video does not match the source count, size or FPS: {path}")
        return count, size, fps


def edge_detection(input_video_path, output_video_path):
    source, destination = Path(input_video_path), Path(output_video_path)
    if destination.suffix != ".mp4":
        raise ValueError("Output path must end in .mp4.")
    with _open_input(source) as (fd_path, source_stat):
        reject_same_file(source, destination, source_stat=source_stat)
        with TemporaryDirectory(prefix=".venturi-", dir=destination.parent) as directory:
            temporary = Path(directory) / "output.mp4"
            with _decode_video(source, fd_path) as (fps, frames):
                first = next(frames)
                size = first.shape[1::-1]
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size, False)
                try:
                    if not writer.isOpened():
                        raise ValueError(f"Cannot open video writer: {destination}")
                    for count, frame in enumerate(chain((first,), frames), 1):
                        writer.write(scharr_edges(frame))
                finally:
                    writer.release()
            video_info(temporary, (count, size, fps))
            temporary.chmod(0o600)
            reject_same_file(source, destination, source_stat=source_stat)
            os.replace(temporary, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video Edge Detection")
    parser.add_argument("input_video", help="Input video file path")
    parser.add_argument("output_video", help="Output video file path")
    args = parser.parse_args()
    try:
        edge_detection(args.input_video, args.output_video)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
