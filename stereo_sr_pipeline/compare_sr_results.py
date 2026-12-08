#!/usr/bin/env python3
"""Compare two JSON reports produced by evaluate_sr.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare native and SR evaluation reports.")
    parser.add_argument("--native", type=Path, required=True, help="Native JSON report.")
    parser.add_argument("--sr", type=Path, required=True, help="SR JSON report.")
    return parser.parse_args()


def read_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    return document["summary"]


def value(summary: dict, key: str, nested: str | None = None) -> float | None:
    item = summary.get(key)
    if nested is not None:
        if not isinstance(item, dict):
            return None
        item = item.get(nested)
    return float(item) if isinstance(item, (int, float)) else None


def format_value(item: float | None, suffix: str = "") -> str:
    return "n/a" if item is None else f"{item:.2f}{suffix}"


def main() -> None:
    args = parse_args()
    native = read_summary(args.native)
    sr = read_summary(args.sr)

    rows = [
        ("Pipeline FPS", value(native, "pipeline_fps"), value(sr, "pipeline_fps"), " FPS"),
        ("Throughput FPS", value(native, "throughput_fps"), value(sr, "throughput_fps"), " FPS"),
        ("Latency p50", value(native, "latency_ms", "p50_ms"), value(sr, "latency_ms", "p50_ms"), " ms"),
        ("Latency p95", value(native, "latency_ms", "p95_ms"), value(sr, "latency_ms", "p95_ms"), " ms"),
        ("PSNR", value(native, "quality", "psnr_db"), value(sr, "quality", "psnr_db"), " dB"),
        ("SSIM", value(native, "quality", "ssim"), value(sr, "quality", "ssim"), ""),
        ("Sharpness", value(native, "quality", "sharpness"), value(sr, "quality", "sharpness"), ""),
        ("Edge density", value(native, "quality", "edge_density"), value(sr, "quality", "edge_density"), ""),
    ]

    print("Metric                 Native        SR        SR - Native")
    print("-" * 64)
    for label, native_value, sr_value, suffix in rows:
        delta = None
        if native_value is not None and sr_value is not None:
            delta = sr_value - native_value
        print(
            f"{label:22s} {format_value(native_value, suffix):>10s} "
            f"{format_value(sr_value, suffix):>10s} {format_value(delta, suffix):>14s}"
        )


if __name__ == "__main__":
    main()
