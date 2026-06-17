from __future__ import annotations

import argparse
import csv
import json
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
    parser = argparse.ArgumentParser(description="Evaluate landmark-assisted LightGlue localization.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset/12"),
    )
    parser.add_argument("--landmark-dir", type=Path, default=None)
    parser.add_argument("--lightglue-json-dir", type=Path, default=Path("outputs/sp_lg_uav12_rotation/json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sp_lg_landmark_assist"))
    parser.add_argument("--magsac-threshold", type=float, default=5.0)
    parser.add_argument("--magsac-confidence", type=float, default=0.999)
    parser.add_argument("--magsac-max-iters", type=int, default=10000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root
    landmark_dir = args.landmark_dir or dataset_root / "landmarks_bigwrap"
    output_dir = ensure_directory(args.output_dir)

    drone_csv = next(path for path in dataset_root.glob("*.csv") if not path.name.endswith("_satellite.csv"))
    drone_rows = read_csv_by_key(drone_csv, "filename")
    satellite_rows = read_csv_by_key(dataset_root / f"{dataset_root.name}_satellite.csv", "mapname")

    rows = []
    for landmark_path in sorted(landmark_dir.glob("*landmarks.csv")):
        pair = landmark_path.name.replace("landmarks.csv", "").replace("-", "_")
        pair_name = f"{pair}.jpg"
        json_path = args.lightglue_json_dir / f"{pair}.json"
        if not json_path.exists():
            continue

        drone_path = dataset_root / "drone" / pair_name
        satellite_path = dataset_root / "satellite" / pair_name
        drone = cv2.imread(str(drone_path), cv2.IMREAD_COLOR)
        satellite = cv2.imread(str(satellite_path), cv2.IMREAD_COLOR)
        if drone is None or satellite is None:
            continue

        lg_uav, lg_sat = read_lightglue_points(json_path)
        lm_uav, lm_sat = read_landmark_points(landmark_path, drone.shape, satellite.shape)
        drone_meta = drone_rows.get(pair_name, {})
        satellite_meta = satellite_rows.get(pair_name, {})

        for mode, pts_uav, pts_sat in [
            ("lightglue_only", lg_uav, lg_sat),
            ("landmarks_only", lm_uav, lm_sat),
            ("lightglue_plus_landmarks", np.vstack([lg_uav, lm_uav]), np.vstack([lg_sat, lm_sat])),
        ]:
            rows.append(
                evaluate_mode(
                    pair_name,
                    mode,
                    pts_uav,
                    pts_sat,
                    drone.shape,
                    satellite.shape,
                    drone_meta,
                    satellite_meta,
                    args.magsac_threshold,
                    args.magsac_confidence,
                    args.magsac_max_iters,
                    len(lg_uav),
                    len(lm_uav),
                )
            )

    write_csv(output_dir / "summary.csv", rows)
    write_mode_summary(output_dir / "mode_summary.csv", rows)
    print(f"Wrote {output_dir / 'summary.csv'}")
    print(f"Wrote {output_dir / 'mode_summary.csv'}")


def read_csv_by_key(path: Path, key: str) -> Dict[str, Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row[key]: row for row in csv.DictReader(handle)}


def read_lightglue_points(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    keypoints_uav = np.asarray(data["keypoints_drone"], dtype=np.float32)
    keypoints_sat = np.asarray(data["keypoints_satellite"], dtype=np.float32)
    matches = np.asarray(data["matches"], dtype=np.int64)
    if matches.size == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    valid = (
        (matches[:, 0] >= 0)
        & (matches[:, 0] < len(keypoints_uav))
        & (matches[:, 1] >= 0)
        & (matches[:, 1] < len(keypoints_sat))
    )
    matches = matches[valid]
    return keypoints_uav[matches[:, 0]], keypoints_sat[matches[:, 1]]


def read_landmark_points(path: Path, drone_shape: Tuple[int, ...], satellite_shape: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
    drone_h, drone_w = drone_shape[:2]
    sat_h, sat_w = satellite_shape[:2]
    uav = []
    sat = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 6 or row[1].strip().lower() != "true":
                continue
            uav_x, uav_y = float(row[2]), float(row[3])
            sat_x, sat_y = float(row[4]), float(row[5])
            if 0 <= uav_x < drone_w and 0 <= uav_y < drone_h and 0 <= sat_x < sat_w and 0 <= sat_y < sat_h:
                uav.append([uav_x, uav_y])
                sat.append([sat_x, sat_y])
    return np.asarray(uav, dtype=np.float32), np.asarray(sat, dtype=np.float32)


def evaluate_mode(
    pair: str,
    mode: str,
    pts_uav: np.ndarray,
    pts_sat: np.ndarray,
    drone_shape: Tuple[int, ...],
    satellite_shape: Tuple[int, ...],
    drone_meta: Dict[str, str],
    satellite_meta: Dict[str, str],
    threshold: float,
    confidence: float,
    max_iters: int,
    lightglue_points: int,
    landmark_points: int,
) -> Dict[str, str | int | bool]:
    homography, inlier_mask = estimate_homography(pts_uav, pts_sat, threshold, confidence, max_iters)
    row: Dict[str, str | int | bool] = {
        "pair": pair,
        "mode": mode,
        "points": len(pts_uav),
        "lightglue_points": lightglue_points,
        "landmark_points": landmark_points,
        "homography_ok": homography is not None,
        "magsac_inliers": int(inlier_mask.sum()),
        "inlier_ratio": format_float(float(inlier_mask.mean()) if len(inlier_mask) else None, 6),
        "localization_error_m": "",
        "success_le_141m": False,
    }
    if homography is None:
        return row

    gt_lat = meta_float(drone_meta, "lat", "latitude")
    gt_lon = meta_float(drone_meta, "lon", "longitude", "lng")
    sat_geo = read_satellite_geo(satellite_meta)
    if gt_lat is None or gt_lon is None or sat_geo is None:
        return row

    drone_h, drone_w = drone_shape[:2]
    sat_h, sat_w = satellite_shape[:2]
    center_sat = project_points(homography, np.array([[drone_w / 2.0, drone_h / 2.0]], dtype=np.float32))[0]
    pred_lat, pred_lon = pixel_to_lat_lon(float(center_sat[0]), float(center_sat[1]), (sat_w, sat_h), sat_geo)
    error = haversine_distance(pred_lat, pred_lon, gt_lat, gt_lon)
    row["localization_error_m"] = format_float(error, 3)
    row["success_le_141m"] = error <= 141.421356
    return row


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


def format_float(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def write_csv(path: Path, rows: List[Dict[str, str | int | bool]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_mode_summary(path: Path, rows: List[Dict[str, str | int | bool]]) -> None:
    by_mode: Dict[str, List[Dict[str, str | int | bool]]] = {}
    for row in rows:
        by_mode.setdefault(str(row["mode"]), []).append(row)
    summary_rows = []
    for mode, mode_rows in by_mode.items():
        errors = [float(row["localization_error_m"]) for row in mode_rows if row["localization_error_m"] != ""]
        summary_rows.append(
            {
                "mode": mode,
                "pairs": len(mode_rows),
                "homography_ok": sum(row["homography_ok"] == True for row in mode_rows),
                "localized": len(errors),
                "success_le_141m": sum(row["success_le_141m"] == True for row in mode_rows),
                "mean_error_m": format_float(float(np.mean(errors)) if errors else None, 3),
                "median_error_m": format_float(float(np.median(errors)) if errors else None, 3),
                "mean_inliers": format_float(float(np.mean([int(row["magsac_inliers"]) for row in mode_rows])), 3),
            }
        )
    write_csv(path, summary_rows)


if __name__ == "__main__":
    main()
