from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any


def byte_entropy(path: Path) -> float:
    data = path.read_bytes()
    if not data:
        return 0.0
    counts = Counter(data)
    total = len(data)
    entropy = -sum((count / total) * math.log2(count / total) for count in counts.values())
    return round(entropy, 6)


def _image_with_pillow(path: Path) -> dict[str, Any]:
    from PIL import Image, ImageFilter, ImageStat  # type: ignore

    with Image.open(path) as image:
        rgb = image.convert("RGB")
        gray = image.convert("L")
        width, height = rgb.size
        stat = ImageStat.Stat(rgb)
        gray_stat = ImageStat.Stat(gray)
        edges = gray.filter(ImageFilter.FIND_EDGES)
        edge_stat = ImageStat.Stat(edges)
        histogram = gray.histogram()
        buckets = []
        for start in range(0, 256, 32):
            buckets.append(sum(histogram[start : start + 32]))
        total = max(sum(buckets), 1)
        return {
            "decoder": "pillow",
            "resolution": {"width": width, "height": height},
            "aspect_ratio": round(width / height, 6) if height else 0.0,
            "brightness": round(gray_stat.mean[0] / 255.0, 6),
            "dominant_color_mean_rgb": [round(value, 3) for value in stat.mean],
            "color_stddev_rgb": [round(value, 3) for value in stat.stddev],
            "edge_density": round(edge_stat.mean[0] / 255.0, 6),
            "histogram_summary": [round(bucket / total, 6) for bucket in buckets],
        }


def _image_with_opencv(path: Path) -> dict[str, Any]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("opencv could not read frame")
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    hist = cv2.calcHist([gray], [0], None, [8], [0, 256]).flatten()
    total = float(hist.sum()) or 1.0
    mean_bgr = image.mean(axis=(0, 1))
    std_bgr = image.std(axis=(0, 1))
    return {
        "decoder": "opencv",
        "resolution": {"width": int(width), "height": int(height)},
        "aspect_ratio": round(float(width) / float(height), 6) if height else 0.0,
        "brightness": round(float(gray.mean()) / 255.0, 6),
        "dominant_color_mean_rgb": [round(float(value), 3) for value in mean_bgr[::-1]],
        "color_stddev_rgb": [round(float(value), 3) for value in std_bgr[::-1]],
        "edge_density": round(float(np.count_nonzero(edges)) / float(edges.size), 6) if edges.size else 0.0,
        "histogram_summary": [round(float(value) / total, 6) for value in hist],
    }


def describe_frame(frame_path: Path, previous_frame_path: Path | None = None) -> dict[str, Any]:
    base = {
        "frame_entropy": byte_entropy(frame_path),
        "frame_size_bytes": frame_path.stat().st_size if frame_path.exists() else 0,
    }
    try:
        image_descriptors = _image_with_pillow(frame_path)
    except Exception:
        try:
            image_descriptors = _image_with_opencv(frame_path)
        except Exception as exc:
            image_descriptors = {
                "decoder": "byte_fallback",
                "descriptor_warning": str(exc),
                "resolution": {"width": 0, "height": 0},
                "aspect_ratio": 0.0,
                "brightness": 0.0,
                "dominant_color_mean_rgb": [],
                "color_stddev_rgb": [],
                "edge_density": 0.0,
                "histogram_summary": [],
            }
    motion_delta = 0.0
    if previous_frame_path and previous_frame_path.is_file():
        motion_delta = round(abs(byte_entropy(frame_path) - byte_entropy(previous_frame_path)), 6)
    return {**base, **image_descriptors, "motion_delta_vs_previous": motion_delta}
