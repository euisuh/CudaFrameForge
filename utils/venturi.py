import argparse
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2


def reject_same_file(source, destination):
    if destination.exists() and source.exists() and source.samefile(destination):
        raise ValueError("Input and output must be different files.")


def scharr_edges(frame):
    green = cv2.extractChannel(frame, 1)
    response = cv2.Scharr(green, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_REPLICATE)
    return cv2.convertScaleAbs(response)


def video_info(path, expected=None):
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video or frame rate: {path}")
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[1::-1] != size:
                raise ValueError(f"Unexpected frame dimensions: {path}")
            count += 1
        if not count:
            raise ValueError(f"No frames decoded: {path}")
        if expected is not None:
            expected_count, expected_size, expected_fps = expected
            if count != expected_count or size != expected_size or abs(fps - expected_fps) > 0.01:
                raise ValueError(f"Output video does not match the source count, size or FPS: {path}")
        return count, size, fps
    finally:
        capture.release()


def edge_detection(input_video_path, output_video_path):
    source, destination = Path(input_video_path), Path(output_video_path)
    reject_same_file(source, destination)
    with TemporaryDirectory(prefix=".venturi-", dir=destination.parent) as directory:
        temporary = Path(directory) / ("output" + destination.suffix)
        capture = cv2.VideoCapture(str(source))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"Cannot read video or frame rate: {source}")
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"No frames decoded: {source}")
            size = frame.shape[1::-1]
            writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size, False)
            try:
                if not writer.isOpened():
                    raise ValueError(f"Cannot open video writer: {destination}")
                count = 0
                while ok:
                    if frame.shape[1::-1] != size:
                        raise ValueError("Source frame dimensions changed.")
                    writer.write(scharr_edges(frame))
                    count += 1
                    ok, frame = capture.read()
            finally:
                writer.release()
        finally:
            capture.release()
        video_info(temporary, (count, size, fps))
        reject_same_file(source, destination)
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
