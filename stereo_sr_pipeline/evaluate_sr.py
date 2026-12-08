#!/usr/bin/env python3
"""Evaluate the stereo SR pipeline on a camera, image, video, or frame folder.

The evaluator uses the same SR model, preprocessing, output scaling, and JPEG
encoding path as ``stereo_sr_server_controlled.py``. It reports throughput,
processing latency, PSNR/SSIM, and no-reference sharpness indicators.

If ``--reference`` is omitted, the input frame is used as a *synthetic*
reference after resizing. This is useful for repeatable regression tests, but
it is not a true high-resolution ground-truth measurement. For real image
quality results, provide a matching high-resolution reference sequence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
import torch

try:
    from .stereo_sr_server_controlled import (
        StereoPreprocessor,
        load_model,
        output_to_bgr,
        rotate,
    )
except ImportError:  # Allows: python evaluate_sr.py from this directory.
    from stereo_sr_server_controlled import (  # type: ignore
        StereoPreprocessor,
        load_model,
        output_to_bgr,
        rotate,
    )


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Benchmark SR image quality, FPS, and latency."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input",
        type=Path,
        help="Input image, video, or folder of frames. Frames are side-by-side BGR images.",
    )
    source.add_argument("--camera", type=int, help="OpenCV camera index for a live test.")
    parser.add_argument(
        "--reference",
        type=Path,
        help=(
            "Matching high-quality image, video, or frame folder. If omitted, the input "
            "is used as a synthetic reference."
        ),
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=script_dir / "weights" / "realesr-general-x4v3.pth",
        help="RealESRGAN weights (default: realesr-general-x4v3.pth).",
    )
    parser.add_argument("--mode", choices=("sr", "native"), default="sr")
    parser.add_argument(
        "--width", type=int, default=1280, help="Requested camera width (combined stereo width)."
    )
    parser.add_argument("--height", type=int, default=480, help="Requested camera height.")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS.")
    parser.add_argument("--mjpg", action="store_true", help="Request MJPEG camera capture.")
    parser.add_argument(
        "--output-scale",
        type=float,
        default=2.0,
        help="SR output size relative to one input frame (default: 2.0).",
    )
    parser.add_argument(
        "--model-input-scale",
        type=float,
        default=None,
        help="Model input size relative to input. Defaults to output-scale / 4.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=65)
    parser.add_argument("--rotate", choices=("none", "90", "180", "270"), default="none")
    parser.add_argument("--flip-y", action="store_true")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="Frames to evaluate; 0 means all frames for files or until Ctrl+C for a camera.",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune"),
        default="reduce-overhead",
    )
    parser.add_argument("--no-channels-last", action="store_true")
    parser.add_argument("--csv", type=Path, help="Write per-frame measurements to CSV.")
    parser.add_argument("--json", type=Path, help="Write summary and per-frame measurements to JSON.")
    parser.add_argument(
        "--save-samples",
        type=Path,
        help="Save input, output, and reference images for the first five frames.",
    )
    parser.add_argument("--quiet", action="store_true", help="Only print the final summary.")
    return parser.parse_args()


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def sorted_frame_paths(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    return sorted(p for p in path.iterdir() if p.is_file() and is_image(p))


class FrameSource:
    """Read images, videos, frame folders, or a live camera one frame at a time."""

    def __init__(
        self,
        path: Optional[Path] = None,
        camera: Optional[int] = None,
        width: int = 1280,
        height: int = 480,
        fps: int = 30,
        mjpg: bool = False,
    ) -> None:
        self.path = path
        self.camera = camera
        self.cap: Optional[cv2.VideoCapture] = None
        self.single_frame: Optional[np.ndarray] = None
        self.paths: list[Path] = []
        self.path_index = 0

        if camera is not None:
            self.cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = cv2.VideoCapture(camera)
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open camera index {camera}")
            if mjpg:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return

        if path is None or not path.exists():
            raise FileNotFoundError(f"Input does not exist: {path}")
        if path.is_dir():
            self.paths = sorted_frame_paths(path)
            if not self.paths:
                raise RuntimeError(f"No supported image frames found in {path}")
        elif is_image(path):
            self.single_frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if self.single_frame is None:
                raise RuntimeError(f"Could not read image: {path}")
        else:
            self.cap = cv2.VideoCapture(str(path))
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open video: {path}")

    def __iter__(self) -> Iterator[tuple[np.ndarray, int, int]]:
        index = 0
        while True:
            if self.single_frame is not None:
                if index > 0:
                    break
                frame = self.single_frame
            elif self.paths:
                if self.path_index >= len(self.paths):
                    break
                frame = cv2.imread(str(self.paths[self.path_index]), cv2.IMREAD_COLOR)
                self.path_index += 1
                if frame is None:
                    raise RuntimeError(f"Could not read image frame: {self.paths[self.path_index - 1]}")
            else:
                if self.cap is None:
                    break
                ok, frame = self.cap.read()
                if not ok:
                    break

            if frame is None:
                break
            # perf_counter_ns is used for durations; it avoids wall-clock changes.
            yield frame, time.perf_counter_ns(), index
            index += 1

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


class ReferenceSource:
    """Reference frames with a single image allowed to repeat for convenience."""

    def __init__(self, path: Optional[Path]) -> None:
        self.source = FrameSource(path=path) if path is not None else None
        self.iterator = iter(self.source) if self.source is not None else None
        self.single: Optional[np.ndarray] = None

        if path is not None and path.is_file() and is_image(path):
            self.single = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if self.single is None:
                raise RuntimeError(f"Could not read reference image: {path}")
            self.source.close()  # The image is already loaded above.
            self.source = None
            self.iterator = None

    def next(self, frame_index: int) -> Optional[np.ndarray]:
        if self.single is not None:
            return self.single
        if self.iterator is None:
            return None
        try:
            frame, _, _ = next(self.iterator)
            return frame
        except StopIteration:
            raise RuntimeError(f"Reference ended before input frame {frame_index}") from None

    def close(self) -> None:
        if self.source is not None:
            self.source.close()


def transform_frame(frame: np.ndarray, rotation: str, flip_y: bool) -> np.ndarray:
    frame = rotate(frame, rotation)
    return cv2.flip(frame, 0) if flip_y else frame


def split_eyes(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    width = frame.shape[1] & ~1
    if frame.ndim != 3 or frame.shape[2] != 3 or width < 2:
        raise ValueError(f"Expected a side-by-side BGR frame, got shape {frame.shape}")
    return frame[:, : width // 2], frame[:, width // 2 : width]


def resize_to(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)


def psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    error = reference.astype(np.float32) - candidate.astype(np.float32)
    mse = float(np.mean(error * error))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def ssim(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Compute standard luminance/contrast/structure SSIM without skimage."""
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cand_gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kernel = (11, 11)
    sigma = 1.5
    mu_ref = cv2.GaussianBlur(ref_gray, kernel, sigma)
    mu_cand = cv2.GaussianBlur(cand_gray, kernel, sigma)
    mu_ref_sq = mu_ref * mu_ref
    mu_cand_sq = mu_cand * mu_cand
    mu_ref_cand = mu_ref * mu_cand
    sigma_ref_sq = cv2.GaussianBlur(ref_gray * ref_gray, kernel, sigma) - mu_ref_sq
    sigma_cand_sq = cv2.GaussianBlur(cand_gray * cand_gray, kernel, sigma) - mu_cand_sq
    sigma_ref_cand = cv2.GaussianBlur(ref_gray * cand_gray, kernel, sigma) - mu_ref_cand
    c1 = 6.5025
    c2 = 58.5225
    numerator = (2.0 * mu_ref_cand + c1) * (2.0 * sigma_ref_cand + c2)
    denominator = (mu_ref_sq + mu_cand_sq + c1) * (sigma_ref_sq + sigma_cand_sq + c2)
    return float(np.mean(numerator / (denominator + 1e-12)))


def sharpness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def edge_density(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return float(np.count_nonzero(edges) / edges.size)


def quality_metrics(
    output: np.ndarray,
    reference: np.ndarray,
    target_width: int,
    target_height: int,
) -> dict[str, float]:
    """Compare both eyes at a common target resolution."""
    output_eval = resize_to(output, target_width, target_height)
    reference_eval = resize_to(reference, target_width, target_height)
    output_left, output_right = split_eyes(output_eval)
    reference_left, reference_right = split_eyes(reference_eval)
    return {
        "psnr_db": float(
            np.mean(
                [
                    psnr(reference_left, output_left),
                    psnr(reference_right, output_right),
                ]
            )
        ),
        "ssim": float(
            np.mean(
                [
                    ssim(reference_left, output_left),
                    ssim(reference_right, output_right),
                ]
            )
        ),
        "sharpness": sharpness(output_eval),
        "edge_density": edge_density(output_eval),
    }


def percentile(values: list[float], value: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), value)) if values else 0.0


def summarize(
    args: argparse.Namespace,
    records: list[dict[str, float]],
    elapsed_s: float,
    output_size: tuple[int, int],
    input_size: tuple[int, int],
    reference_type: str,
) -> dict:
    count = len(records)
    total_processing_s = sum(record["pipeline_ms"] for record in records) / 1000.0
    latencies = [record["pipeline_ms"] for record in records]
    inference = [record["inference_ms"] for record in records]
    preprocessing = [record["preprocess_ms"] for record in records]
    postprocessing = [record["postprocess_ms"] for record in records]
    encoding = [record["jpeg_encode_ms"] for record in records]

    def stage(values: list[float]) -> dict[str, float]:
        return {
            "mean_ms": float(np.mean(values)) if values else 0.0,
            "p50_ms": percentile(values, 50),
            "p95_ms": percentile(values, 95),
        }

    quality_keys = ("psnr_db", "ssim", "sharpness", "edge_density")
    quality = {
        key: float(np.mean([record[key] for record in records]))
        for key in quality_keys
        if records and key in records[0]
    }
    return {
        "mode": args.mode,
        "frames": count,
        "input_resolution": f"{input_size[0]}x{input_size[1]}",
        "output_resolution": f"{output_size[0]}x{output_size[1]}",
        "output_scale": args.output_scale,
        "reference": reference_type,
        "throughput_fps": count / elapsed_s if elapsed_s > 0 else 0.0,
        "pipeline_fps": count / total_processing_s if total_processing_s > 0 else 0.0,
        "latency_ms": stage(latencies),
        "preprocess_ms": stage(preprocessing),
        "inference_ms": stage(inference),
        "postprocess_ms": stage(postprocessing),
        "jpeg_encode_ms": stage(encoding),
        "quality": quality,
    }


def print_summary(summary: dict) -> None:
    print("\n=== SR evaluation summary ===")
    print(f"Mode:                {summary['mode']}")
    print(f"Frames:              {summary['frames']}")
    print(f"Input resolution:    {summary['input_resolution']}")
    print(f"Output resolution:   {summary['output_resolution']}")
    print(f"Reference:           {summary['reference']}")
    print(f"Throughput FPS:      {summary['throughput_fps']:.2f}")
    print(f"Pipeline FPS:        {summary['pipeline_fps']:.2f}")
    latency = summary["latency_ms"]
    print(
        f"Latency:             {latency['mean_ms']:.2f} ms mean, "
        f"{latency['p50_ms']:.2f} ms p50, {latency['p95_ms']:.2f} ms p95"
    )
    for label, key in (
        ("Preprocess", "preprocess_ms"),
        ("Inference", "inference_ms"),
        ("Postprocess", "postprocess_ms"),
        ("JPEG encode", "jpeg_encode_ms"),
    ):
        print(f"{label + ':':20s}{summary[key]['mean_ms']:.2f} ms mean")
    quality = summary["quality"]
    if quality:
        print(f"PSNR:                {quality['psnr_db']:.2f} dB")
        print(f"SSIM:                {quality['ssim']:.4f}")
        print(f"Sharpness:           {quality['sharpness']:.2f}")
        print(f"Edge density:        {quality['edge_density']:.4f}")


def write_csv(path: Path, records: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def write_json(path: Path, summary: dict, records: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "frames": records}, handle, indent=2)


def save_sample_images(
    directory: Path,
    frame_index: int,
    input_frame: np.ndarray,
    output_frame: np.ndarray,
    reference_frame: np.ndarray,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"frame_{frame_index:04d}"
    cv2.imwrite(str(directory / f"{stem}_input.jpg"), input_frame)
    cv2.imwrite(str(directory / f"{stem}_output.jpg"), output_frame)
    cv2.imwrite(str(directory / f"{stem}_reference.jpg"), reference_frame)


def validate_args(args: argparse.Namespace) -> None:
    if args.width < 2 or args.height < 1 or args.fps < 1:
        raise ValueError("Camera width/height/FPS must be positive")
    if args.max_frames < 0:
        raise ValueError("--max-frames cannot be negative")
    if args.output_scale <= 0:
        raise ValueError("--output-scale must be positive")
    if args.model_input_scale is not None and not 0 < args.model_input_scale <= 1:
        raise ValueError("--model-input-scale must be greater than 0 and at most 1")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be between 1 and 100")
    if args.warmup < 0:
        raise ValueError("--warmup cannot be negative")
    if args.reference is not None and not args.reference.exists():
        raise FileNotFoundError(f"Reference does not exist: {args.reference}")


def evaluate(args: argparse.Namespace) -> tuple[dict, list[dict[str, float]]]:
    validate_args(args)
    if args.model_input_scale is None:
        args.model_input_scale = args.output_scale / 4.0
    if not 0 < args.model_input_scale <= 1:
        raise ValueError("The derived model input scale must be greater than 0 and at most 1")

    input_source = FrameSource(
        path=args.input,
        camera=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        mjpg=args.mjpg,
    )
    reference_source = ReferenceSource(args.reference)
    records: list[dict[str, float]] = []
    model = None
    preprocessor: Optional[StereoPreprocessor] = None
    warmed_up = False
    input_size: Optional[tuple[int, int]] = None
    wall_start = 0.0
    wall_end = 0.0
    sample_count = 0
    reference_type = "provided" if args.reference is not None else "synthetic-input"
    quality_size: Optional[tuple[int, int]] = None
    actual_output_size: Optional[tuple[int, int]] = None

    try:
        if args.mode == "sr":
            channels_last = not args.no_channels_last
            model = load_model(args.weights, channels_last, args.compile, args.compile_mode)
            if not args.quiet:
                print(f"GPU: {torch.cuda.get_device_name(0)}")
                print(
                    f"SR settings: model input scale={args.model_input_scale:.3f}, "
                    f"output scale={args.output_scale:.3f}"
                )

        with torch.inference_mode():
            wall_start = time.perf_counter()
            for frame, _, frame_index in input_source:
                if args.max_frames and len(records) >= args.max_frames:
                    break
                frame = transform_frame(frame, args.rotate, args.flip_y)
                if frame.shape[1] & 1:
                    frame = frame[:, :-1]
                if frame.shape[0] < 1 or frame.shape[1] < 2:
                    raise ValueError(f"Invalid stereo frame shape: {frame.shape}")

                if input_size is None:
                    input_size = (frame.shape[1], frame.shape[0])
                    target_eye_width = max(1, int(round((frame.shape[1] // 2) * args.output_scale)))
                    target_height = max(1, int(round(frame.shape[0] * args.output_scale)))
                    quality_size = (target_eye_width * 2, target_height)

                reference_frame = reference_source.next(frame_index)
                if reference_frame is None:
                    reference_frame = frame
                reference_frame = transform_frame(reference_frame, args.rotate, args.flip_y)
                if reference_frame.shape[1] & 1:
                    reference_frame = reference_frame[:, :-1]

                if args.mode == "native":
                    pipeline_start = time.perf_counter_ns()
                    output_frame = frame
                    preprocess_ms = 0.0
                    inference_ms = 0.0
                    postprocess_ms = 0.0
                else:
                    eye_width = frame.shape[1] // 2
                    eye_height = frame.shape[0]
                    if (
                        preprocessor is None
                        or preprocessor.source_eye_width != eye_width
                        or preprocessor.source_eye_height != eye_height
                    ):
                        preprocessor = StereoPreprocessor(
                            eye_width,
                            eye_height,
                            args.model_input_scale,
                            not args.no_channels_last,
                        )
                        warmed_up = False

                    if not warmed_up:
                        warmup_batch = preprocessor.make_input(frame)
                        for _ in range(args.warmup):
                            model(warmup_batch)
                        if args.warmup:
                            torch.cuda.synchronize()
                        warmed_up = True

                    pipeline_start = time.perf_counter_ns()
                    preprocess_start = pipeline_start
                    batch = preprocessor.make_input(frame)
                    torch.cuda.synchronize()
                    preprocess_ms = (time.perf_counter_ns() - preprocess_start) / 1e6
                    inference_start = time.perf_counter_ns()
                    output = model(batch)
                    torch.cuda.synchronize()
                    inference_ms = (time.perf_counter_ns() - inference_start) / 1e6

                    target_size = (
                        max(1, int(round(eye_height * args.output_scale))),
                        max(1, int(round(eye_width * args.output_scale))),
                    )
                    postprocess_start = time.perf_counter_ns()
                    if output.shape[-2:] != target_size:
                        output = torch.nn.functional.interpolate(
                            output,
                            size=target_size,
                            mode="bicubic",
                            align_corners=False,
                        )
                    stereo_rgb = torch.cat((output[0], output[1]), dim=2)
                    output_frame = output_to_bgr(stereo_rgb)
                    postprocess_ms = (time.perf_counter_ns() - postprocess_start) / 1e6

                encode_start = time.perf_counter_ns()
                ok, encoded = cv2.imencode(
                    ".jpg",
                    output_frame,
                    (cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality),
                )
                if not ok:
                    raise RuntimeError(f"JPEG encoding failed at frame {frame_index}")
                jpeg_encode_ms = (time.perf_counter_ns() - encode_start) / 1e6
                pipeline_ms = (time.perf_counter_ns() - pipeline_start) / 1e6
                actual_output_size = (output_frame.shape[1], output_frame.shape[0])

                metrics = quality_metrics(
                    output_frame,
                    reference_frame,
                    quality_size[0],
                    quality_size[1],
                )
                record: dict[str, float] = {
                    "frame": float(frame_index),
                    "pipeline_ms": pipeline_ms,
                    "preprocess_ms": preprocess_ms,
                    "inference_ms": inference_ms,
                    "postprocess_ms": postprocess_ms,
                    "jpeg_encode_ms": jpeg_encode_ms,
                    "jpeg_bytes": float(encoded.nbytes),
                    **metrics,
                }
                records.append(record)

                if args.save_samples is not None and sample_count < 5:
                    save_sample_images(
                        args.save_samples,
                        frame_index,
                        frame,
                        output_frame,
                        reference_frame,
                    )
                    sample_count += 1

                wall_end = time.perf_counter()
                if not args.quiet and len(records) % 10 == 0:
                    print(
                        f"Frame {len(records)}: {1.0 / max(pipeline_ms / 1000.0, 1e-9):.2f} "
                        f"pipeline FPS, {pipeline_ms:.2f} ms latency"
                    )
    finally:
        input_source.close()
        reference_source.close()

    if not records or input_size is None or actual_output_size is None or quality_size is None:
        raise RuntimeError("No frames were evaluated")
    elapsed_s = max(wall_end - wall_start, 1e-9)
    summary = summarize(args, records, elapsed_s, actual_output_size, input_size, reference_type)
    summary["quality_comparison_resolution"] = f"{quality_size[0]}x{quality_size[1]}"
    return summary, records


def main() -> None:
    args = parse_args()
    summary, records = evaluate(args)
    print_summary(summary)
    if args.csv is not None:
        write_csv(args.csv, records)
        print(f"Per-frame CSV:       {args.csv}")
    if args.json is not None:
        write_json(args.json, summary, records)
        print(f"JSON report:         {args.json}")


if __name__ == "__main__":
    main()
