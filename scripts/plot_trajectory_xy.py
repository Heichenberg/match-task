from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Iterable, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_FAILURE_THRESHOLD_M = 100.0 * math.sqrt(2.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot GT and predicted trajectories from summary.csv.")
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument(
        "--failure-threshold-m",
        type=float,
        default=DEFAULT_FAILURE_THRESHOLD_M,
        help="Rows with localization_error_m above this threshold are treated as failed matches and skipped.",
    )
    return parser.parse_args()


def read_points(path: Path, failure_threshold_m: float) -> Tuple[np.ndarray, np.ndarray, int, int]:
    gt_points = []
    pred_points = []
    skipped_failed = 0
    skipped_missing = 0
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            localization_error_m = _as_float(row.get("localization_error_m"))
            if localization_error_m is None:
                skipped_missing += 1
                continue
            if localization_error_m > failure_threshold_m:
                skipped_failed += 1
                continue
            gt_lat = _as_float(row.get("gt_lat"))
            gt_lon = _as_float(row.get("gt_lon"))
            pred_lat = _as_float(row.get("pred_lat"))
            pred_lon = _as_float(row.get("pred_lon"))
            if gt_lat is None or gt_lon is None or pred_lat is None or pred_lon is None:
                skipped_missing += 1
                continue
            gt_points.append((gt_lat, gt_lon))
            pred_points.append((pred_lat, pred_lon))
    if not gt_points:
        raise ValueError(f"No valid gt/pred lat/lon rows found in {path}")
    origin = gt_points[0]
    gt_xy = np.asarray([lat_lon_to_xy_m(lat, lon, origin) for lat, lon in gt_points], dtype=np.float32)
    pred_xy = np.asarray([lat_lon_to_xy_m(lat, lon, origin) for lat, lon in pred_points], dtype=np.float32)
    return gt_xy, pred_xy, skipped_failed, skipped_missing


def lat_lon_to_xy_m(lat: float, lon: float, origin: Tuple[float, float]) -> Tuple[float, float]:
    origin_lat, origin_lon = origin
    east = haversine_m(origin_lat, origin_lon, origin_lat, lon)
    north = haversine_m(origin_lat, origin_lon, lat, origin_lon)
    if lon < origin_lon:
        east = -east
    if lat < origin_lat:
        north = -north
    return east, north


def haversine_m(lat0: float, lon0: float, lat1: float, lon1: float) -> float:
    radius_m = 6371000.0
    phi0 = math.radians(lat0)
    phi1 = math.radians(lat1)
    d_phi = math.radians(lat1 - lat0)
    d_lambda = math.radians(lon1 - lon0)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi0) * math.cos(phi1) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * radius_m * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def draw_trajectory(
    gt_xy: np.ndarray,
    pred_xy: np.ndarray,
    output: Path,
    title: str,
    failure_threshold_m: float,
    skipped_failed: int,
    skipped_missing: int,
) -> None:
    canvas_w, canvas_h = 1400, 1000
    margin_left, margin_right = 110, 50
    margin_top, margin_bottom = 85, 105
    plot_w = canvas_w - margin_left - margin_right
    plot_h = canvas_h - margin_top - margin_bottom
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    all_points = np.vstack([gt_xy, pred_xy])
    min_xy = all_points.min(axis=0)
    max_xy = all_points.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1.0)
    padding = span * 0.08
    min_xy -= padding
    max_xy += padding
    span = np.maximum(max_xy - min_xy, 1.0)

    def to_canvas(point: Iterable[float]) -> Tuple[int, int]:
        point = np.asarray(point)
        x = margin_left + (point[0] - min_xy[0]) / span[0] * plot_w
        y = margin_top + (1.0 - (point[1] - min_xy[1]) / span[1]) * plot_h
        return int(round(x)), int(round(y))

    cv2.rectangle(canvas, (margin_left, margin_top), (margin_left + plot_w, margin_top + plot_h), (40, 40, 40), 1, cv2.LINE_AA)
    for i in range(6):
        tx = margin_left + int(round(i / 5 * plot_w))
        x_value = min_xy[0] + i / 5 * span[0]
        cv2.line(canvas, (tx, margin_top), (tx, margin_top + plot_h), (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{x_value:.1f}", (tx - 35, margin_top + plot_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 90, 90), 1, cv2.LINE_AA)

        ty = margin_top + int(round(i / 5 * plot_h))
        y_value = max_xy[1] - i / 5 * span[1]
        cv2.line(canvas, (margin_left, ty), (margin_left + plot_w, ty), (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{y_value:.1f}", (22, ty + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 90, 90), 1, cv2.LINE_AA)

    gt_canvas = np.asarray([to_canvas(point) for point in gt_xy], dtype=np.int32)
    pred_canvas = np.asarray([to_canvas(point) for point in pred_xy], dtype=np.int32)
    cv2.polylines(canvas, [gt_canvas.reshape(-1, 1, 2)], False, (230, 90, 20), 3, cv2.LINE_AA)
    cv2.polylines(canvas, [pred_canvas.reshape(-1, 1, 2)], False, (35, 35, 220), 2, cv2.LINE_AA)

    for gt, pred in zip(gt_canvas, pred_canvas):
        cv2.line(canvas, tuple(gt), tuple(pred), (175, 175, 175), 1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(gt), 4, (230, 90, 20), -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pred), 4, (35, 35, 220), -1, cv2.LINE_AA)

    errors = np.linalg.norm(pred_xy - gt_xy, axis=1)
    cv2.putText(canvas, title, (margin_left, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(canvas, "X / East (m)", (canvas_w // 2 - 75, canvas_h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Y / North (m)", (18, canvas_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, "blue: ground truth trajectory", (margin_left + 15, margin_top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 90, 20), 2, cv2.LINE_AA)
    cv2.putText(canvas, "red: predicted positions", (margin_left + 15, margin_top + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 35, 220), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        (
            f"used={len(gt_xy)} failed_skipped={skipped_failed} missing_skipped={skipped_missing} "
            f"threshold={failure_threshold_m:.3f}m mean_error={errors.mean():.2f}m median_error={np.median(errors):.2f}m"
        ),
        (margin_left, canvas_h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output), canvas)


def _as_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def main() -> None:
    args = parse_args()
    gt_xy, pred_xy, skipped_failed, skipped_missing = read_points(
        args.summary_csv,
        args.failure_threshold_m,
    )
    output = args.output or args.summary_csv.with_name("trajectory_xy.jpg")
    title = args.title or args.summary_csv.parent.name
    draw_trajectory(
        gt_xy,
        pred_xy,
        output,
        title,
        args.failure_threshold_m,
        skipped_failed,
        skipped_missing,
    )
    print(f"{output} used={len(gt_xy)} failed_skipped={skipped_failed} missing_skipped={skipped_missing}")


if __name__ == "__main__":
    main()
