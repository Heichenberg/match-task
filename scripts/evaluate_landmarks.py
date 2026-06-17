from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.file import ensure_directory
from utils.geo import haversine_distance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate manually annotated UAV/satellite landmarks.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset/12"),
    )
    parser.add_argument("--landmark-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/landmark_quality"))
    parser.add_argument("--magsac-threshold", type=float, default=5.0)
    parser.add_argument("--magsac-confidence", type=float, default=0.999)
    parser.add_argument("--magsac-max-iters", type=int, default=10000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root
    landmark_dir = args.landmark_dir or dataset_root / "landmarks_bigwrap"
    output_dir = ensure_directory(args.output_dir)
    vis_dir = ensure_directory(output_dir / "visualization")

    drone_csv = next(path for path in dataset_root.glob("*.csv") if not path.name.endswith("_satellite.csv"))
    drone_rows = read_csv_by_key(drone_csv, "filename")
    satellite_rows = read_csv_by_key(dataset_root / f"{dataset_root.name}_satellite.csv", "mapname")

    rows = []
    for landmark_path in sorted(landmark_dir.glob("*landmarks.csv")):
        pair_name = landmark_path.name.replace("landmarks.csv", ".jpg").replace("-", "_")
        drone_path = dataset_root / "drone" / pair_name
        satellite_path = dataset_root / "satellite" / pair_name
        if not drone_path.exists() or not satellite_path.exists():
            continue

        drone = cv2.imread(str(drone_path), cv2.IMREAD_COLOR)
        satellite = cv2.imread(str(satellite_path), cv2.IMREAD_COLOR)
        if drone is None or satellite is None:
            continue

        landmarks = read_landmarks(landmark_path)
        drone_h, drone_w = drone.shape[:2]
        sat_h, sat_w = satellite.shape[:2]
        in_bounds = [
            item
            for item in landmarks
            if 0 <= item["uav_x"] < drone_w
            and 0 <= item["uav_y"] < drone_h
            and 0 <= item["satellite_x"] < sat_w
            and 0 <= item["satellite_y"] < sat_h
        ]
        pts_uav = np.asarray([[item["uav_x"], item["uav_y"]] for item in in_bounds], dtype=np.float32)
        pts_sat = np.asarray([[item["satellite_x"], item["satellite_y"]] for item in in_bounds], dtype=np.float32)

        homography, inlier_mask = estimate_homography(
            pts_uav,
            pts_sat,
            args.magsac_threshold,
            args.magsac_confidence,
            args.magsac_max_iters,
        )
        metrics = summarize_pair(
            pair_name,
            landmarks,
            in_bounds,
            pts_uav,
            pts_sat,
            homography,
            inlier_mask,
            drone.shape,
            satellite.shape,
            drone_rows.get(pair_name, {}),
            satellite_rows.get(pair_name, {}),
        )
        rows.append(metrics)
        draw_quality_visualization(
            vis_dir / f"{Path(pair_name).stem}_landmark_quality.jpg",
            drone,
            satellite,
            pts_uav,
            pts_sat,
            homography,
            inlier_mask,
            metrics,
        )

    write_summary(output_dir / "summary.csv", rows)
    write_report(output_dir / "report.md", rows, landmark_dir)
    print(f"Wrote {output_dir / 'summary.csv'}")
    print(f"Wrote {output_dir / 'report.md'}")
    print(f"Wrote {len(rows)} visualization images to {vis_dir}")


def read_csv_by_key(path: Path, key: str) -> Dict[str, Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row[key]: row for row in csv.DictReader(handle)}


def read_landmarks(path: Path) -> List[Dict[str, float | str | bool]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 6:
                continue
            is_valid = row[1].strip().lower() == "true"
            if not is_valid:
                continue
            rows.append(
                {
                    "point_id": row[0],
                    "is_valid": is_valid,
                    "uav_x": float(row[2]),
                    "uav_y": float(row[3]),
                    "satellite_x": float(row[4]),
                    "satellite_y": float(row[5]),
                }
            )
    return rows


def estimate_homography(
    pts_uav: np.ndarray,
    pts_sat: np.ndarray,
    threshold: float,
    confidence: float,
    max_iters: int,
) -> Tuple[np.ndarray | None, np.ndarray]:
    if len(pts_uav) < 4:
        return None, np.zeros((len(pts_uav),), dtype=bool)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    homography, mask = cv2.findHomography(
        pts_uav,
        pts_sat,
        method,
        ransacReprojThreshold=threshold,
        maxIters=max_iters,
        confidence=confidence,
    )
    if homography is None or mask is None:
        return None, np.zeros((len(pts_uav),), dtype=bool)
    return homography, mask.reshape(-1).astype(bool)


def summarize_pair(
    pair_name: str,
    landmarks: List[Dict[str, float | str | bool]],
    in_bounds: List[Dict[str, float | str | bool]],
    pts_uav: np.ndarray,
    pts_sat: np.ndarray,
    homography: np.ndarray | None,
    inlier_mask: np.ndarray,
    drone_shape: Tuple[int, ...],
    satellite_shape: Tuple[int, ...],
    drone_meta: Dict[str, str],
    satellite_meta: Dict[str, str],
) -> Dict[str, str | int | bool]:
    row: Dict[str, str | int | bool] = {
        "pair": pair_name,
        "valid_points": len(landmarks),
        "in_bounds_points": len(in_bounds),
        "out_of_bounds_points": len(landmarks) - len(in_bounds),
        "homography_ok": homography is not None,
        "magsac_inliers": int(inlier_mask.sum()),
        "inlier_ratio": format_float(float(inlier_mask.mean()) if len(inlier_mask) else None, 6),
        "median_reprojection_error_px": "",
        "mean_reprojection_error_px": "",
        "max_reprojection_error_px": "",
        "localization_error_m": "",
        "quality": "bad",
        "note": "",
    }
    if homography is None or len(pts_uav) == 0:
        row["note"] = "homography_failed_or_too_few_points"
        return row

    projected = project_points(homography, pts_uav)
    errors = np.linalg.norm(projected - pts_sat, axis=1)
    row["median_reprojection_error_px"] = format_float(float(np.median(errors)), 3)
    row["mean_reprojection_error_px"] = format_float(float(errors.mean()), 3)
    row["max_reprojection_error_px"] = format_float(float(errors.max()), 3)

    gt_lat = meta_float(drone_meta, "lat", "latitude")
    gt_lon = meta_float(drone_meta, "lon", "longitude", "lng")
    sat_geo = read_satellite_geo(satellite_meta)
    if gt_lat is not None and gt_lon is not None and sat_geo is not None:
        drone_h, drone_w = drone_shape[:2]
        sat_h, sat_w = satellite_shape[:2]
        center_sat = project_points(
            homography,
            np.array([[drone_w / 2.0, drone_h / 2.0]], dtype=np.float32),
        )[0]
        pred_lat, pred_lon = pixel_to_lat_lon(float(center_sat[0]), float(center_sat[1]), (sat_w, sat_h), sat_geo)
        row["localization_error_m"] = format_float(haversine_distance(pred_lat, pred_lon, gt_lat, gt_lon), 3)

    localization_error = parse_optional_float(str(row["localization_error_m"]))
    median_error = parse_optional_float(str(row["median_reprojection_error_px"]))
    inlier_ratio = parse_optional_float(str(row["inlier_ratio"])) or 0.0
    if len(in_bounds) >= 6 and inlier_ratio >= 0.75 and median_error is not None and median_error <= 5.0:
        row["quality"] = "good"
    elif len(in_bounds) >= 4 and inlier_ratio >= 0.5 and median_error is not None and median_error <= 10.0:
        row["quality"] = "usable"
    else:
        row["quality"] = "check"
    if localization_error is not None and localization_error > 141.421:
        row["note"] = "center_error_exceeds_tile_diagonal_threshold"
    return row


def draw_quality_visualization(
    output_path: Path,
    drone: np.ndarray,
    satellite: np.ndarray,
    pts_uav: np.ndarray,
    pts_sat: np.ndarray,
    homography: np.ndarray | None,
    inlier_mask: np.ndarray,
    metrics: Dict[str, str | int | bool],
) -> None:
    canvas = concat_images(drone, satellite)
    offset_x = drone.shape[1]
    for idx, (uav_pt, sat_pt) in enumerate(zip(pts_uav, pts_sat)):
        is_inlier = bool(inlier_mask[idx]) if idx < len(inlier_mask) else False
        color = (40, 220, 40) if is_inlier else (40, 40, 230)
        p0 = tuple(np.round(uav_pt).astype(int))
        p1_raw = np.round(sat_pt).astype(int)
        p1 = (int(p1_raw[0] + offset_x), int(p1_raw[1]))
        cv2.circle(canvas, p0, 6, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 6, color, -1, cv2.LINE_AA)
        cv2.line(canvas, p0, p1, color, 2, cv2.LINE_AA)

    if homography is not None:
        draw_projected_frame(canvas, homography, drone.shape, offset_x)
    text = (
        f"{metrics['pair']} points={metrics['in_bounds_points']} "
        f"inliers={metrics['magsac_inliers']} med_px={metrics['median_reprojection_error_px']} "
        f"loc_m={metrics['localization_error_m']} quality={metrics['quality']}"
    )
    cv2.putText(canvas, text, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, text, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(output_path), canvas)


def draw_projected_frame(canvas: np.ndarray, homography: np.ndarray, drone_shape: Tuple[int, ...], offset_x: int) -> None:
    h, w = drone_shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    projected = project_points(homography, corners)
    projected[:, 0] += offset_x
    cv2.polylines(canvas, [np.round(projected).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 4, cv2.LINE_AA)
    center = project_points(homography, np.array([[w / 2.0, h / 2.0]], dtype=np.float32))[0]
    center = (int(round(center[0] + offset_x)), int(round(center[1])))
    cv2.drawMarker(canvas, center, (0, 0, 255), cv2.MARKER_CROSS, 34, 4, cv2.LINE_AA)


def concat_images(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    height = max(left.shape[0], right.shape[0])
    canvas = np.zeros((height, left.shape[1] + right.shape[1], 3), dtype=np.uint8)
    canvas[: left.shape[0], : left.shape[1]] = left
    canvas[: right.shape[0], left.shape[1] :] = right
    return canvas


def project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    projected = cv2.perspectiveTransform(points.reshape(1, -1, 2).astype(np.float32), homography)
    return projected.reshape(-1, 2)


def read_satellite_geo(meta: Dict[str, str]) -> Tuple[float, float, float, float] | None:
    try:
        return (
            float(meta["LT_lat_map"]),
            float(meta["LT_lon_map"]),
            float(meta["RB_lat_map"]),
            float(meta["RB_lon_map"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def pixel_to_lat_lon(
    x: float,
    y: float,
    image_size: Tuple[int, int],
    geo: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    width, height = image_size
    lt_lat, lt_lon, rb_lat, rb_lon = geo
    lat = lt_lat + (rb_lat - lt_lat) * y / height
    lon = lt_lon + (rb_lon - lt_lon) * x / width
    return lat, lon


def meta_float(meta: Dict[str, str], *keys: str) -> float | None:
    for key in keys:
        value = meta.get(key)
        if value not in (None, ""):
            return float(value)
    return None


def parse_optional_float(value: str) -> float | None:
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def format_float(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def write_summary(path: Path, rows: List[Dict[str, str | int | bool]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: List[Dict[str, str | int | bool]], landmark_dir: Path) -> None:
    total = len(rows)
    good = sum(1 for row in rows if row["quality"] == "good")
    usable = sum(1 for row in rows if row["quality"] == "usable")
    check = sum(1 for row in rows if row["quality"] == "check")
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Landmark Quality Report\n\n")
        handle.write(f"Landmark directory: `{landmark_dir}`\n\n")
        handle.write(f"- Files evaluated: {total}\n")
        handle.write(f"- good: {good}\n")
        handle.write(f"- usable: {usable}\n")
        handle.write(f"- check: {check}\n\n")
        handle.write("| pair | quality | points | inliers | inlier_ratio | median_px | localization_m | note |\n")
        handle.write("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |\n")
        for row in rows:
            handle.write(
                f"| {row['pair']} | {row['quality']} | {row['in_bounds_points']} | "
                f"{row['magsac_inliers']} | {row['inlier_ratio']} | "
                f"{row['median_reprojection_error_px']} | {row['localization_error_m']} | {row['note']} |\n"
            )


if __name__ == "__main__":
    main()
