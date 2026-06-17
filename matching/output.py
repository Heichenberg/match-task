from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from utils.file import ensure_directory
from .base import MatchResult
from .dataset import ImagePair


def to_serializable(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {key: to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    return value


class MatchOutputWriter:
    def __init__(
        self,
        output_dir: str | Path,
        save_json: bool = True,
        save_visualization: bool = False,
        visualization_dir: str | Path | None = None,
        evaluate_geolocation: bool = False,
        magsac_threshold: float = 5.0,
        magsac_confidence: float = 0.999,
        magsac_max_iters: int = 10000,
    ) -> None:
        self.output_dir = ensure_directory(Path(output_dir))
        self.save_json = save_json
        self.save_visualization = save_visualization
        self.evaluate_geolocation = evaluate_geolocation
        self.magsac_threshold = magsac_threshold
        self.magsac_confidence = magsac_confidence
        self.magsac_max_iters = magsac_max_iters
        self.json_dir = ensure_directory(self.output_dir / "json") if save_json else None
        if save_visualization:
            self.vis_dir = ensure_directory(Path(visualization_dir) if visualization_dir else self.output_dir / "visualization")
        else:
            self.vis_dir = None
        self.rows: List[Dict[str, Any]] = []

    def write_pair(
        self,
        pair: ImagePair,
        result: MatchResult,
        drone_image: np.ndarray | None = None,
        satellite_image: np.ndarray | None = None,
    ) -> None:
        pair_name = pair.drone_image_path.stem
        match_count = len(result.matches) if result.matches is not None else 0
        metrics: Dict[str, Any] = {}
        if self.evaluate_geolocation and drone_image is not None and satellite_image is not None:
            metrics = self._evaluate_geolocation(pair, result, drone_image, satellite_image)

        row = {
            "pair": pair_name,
            "drone_image": str(pair.drone_image_path),
            "satellite_image": str(pair.satellite_image_path),
            "match_count": match_count,
        }
        row.update(metrics)
        self.rows.append(row)

        if self.json_dir is not None:
            self._write_json(self.json_dir / f"{pair_name}.json", pair, result)

        if self.vis_dir is not None and drone_image is not None and satellite_image is not None:
            self._write_visualization(self.vis_dir / f"{pair_name}.jpg", drone_image, satellite_image, result)

    def finalize(self) -> None:
        summary_path = self.output_dir / "summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            fieldnames = _collect_fieldnames(self.rows)
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)

    def _write_json(self, output_file: Path, pair: ImagePair, result: MatchResult) -> None:
        with output_file.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "drone_image": str(pair.drone_image_path),
                    "satellite_image": str(pair.satellite_image_path),
                    "metadata": to_serializable(result.metadata),
                    "keypoints_drone": to_serializable(result.keypoints_drone),
                    "keypoints_satellite": to_serializable(result.keypoints_satellite),
                    "matches": to_serializable(result.matches),
                    "scores": to_serializable(result.scores),
                    "transform": to_serializable(result.transform),
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )

    def _write_visualization(
        self,
        output_file: Path,
        drone_image: np.ndarray,
        satellite_image: np.ndarray,
        result: MatchResult,
    ) -> None:
        keypoints_drone = np.asarray(to_serializable(result.keypoints_drone), dtype=np.float32)
        keypoints_satellite = np.asarray(to_serializable(result.keypoints_satellite), dtype=np.float32)
        matches = np.asarray(to_serializable(result.matches), dtype=np.int64)
        if keypoints_drone.size == 0 or keypoints_satellite.size == 0 or matches.size == 0:
            return

        left = _to_uint8_bgr(drone_image)
        right = _to_uint8_bgr(satellite_image)
        canvas = _concat_images(left, right)
        offset_x = left.shape[1]
        pts_drone, pts_sat = _matched_points(keypoints_drone, keypoints_satellite, matches)

        for drone_idx, satellite_idx in matches[:500]:
            if drone_idx >= len(keypoints_drone) or satellite_idx >= len(keypoints_satellite):
                continue
            p0 = tuple(np.round(keypoints_drone[drone_idx]).astype(int))
            p1_raw = np.round(keypoints_satellite[satellite_idx]).astype(int)
            p1 = (int(p1_raw[0] + offset_x), int(p1_raw[1]))
            color = (0, 220, 80)
            cv2.circle(canvas, p0, 2, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, p1, 2, color, -1, lineType=cv2.LINE_AA)
            cv2.line(canvas, p0, p1, color, 1, lineType=cv2.LINE_AA)

        homography = None
        inliers = 0
        if len(pts_drone) >= 4:
            homography, inlier_mask = _estimate_homography(
                pts_drone,
                pts_sat,
                self.magsac_threshold,
                self.magsac_confidence,
                self.magsac_max_iters,
            )
            inliers = int(inlier_mask.sum())
        if homography is not None:
            _draw_homography_overlay(canvas, homography, left.shape, offset_x)
        cv2.putText(
            canvas,
            f"matches={len(pts_drone)} MAGSAC++ inliers={inliers}",
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"matches={len(pts_drone)} MAGSAC++ inliers={inliers}",
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(output_file), canvas)

    def _evaluate_geolocation(
        self,
        pair: ImagePair,
        result: MatchResult,
        drone_image: np.ndarray,
        satellite_image: np.ndarray,
    ) -> Dict[str, Any]:
        keypoints_drone = np.asarray(to_serializable(result.keypoints_drone), dtype=np.float32)
        keypoints_satellite = np.asarray(to_serializable(result.keypoints_satellite), dtype=np.float32)
        matches = np.asarray(to_serializable(result.matches), dtype=np.int64)
        base_metrics = {
            "magsac_inliers": 0,
            "inlier_ratio": "",
            "homography_ok": False,
            "pred_lat": "",
            "pred_lon": "",
            "gt_lat": "",
            "gt_lon": "",
            "localization_error_m": "",
            "mean_match_error_m": "",
            "median_match_error_m": "",
            "max_match_error_m": "",
        }
        if keypoints_drone.size == 0 or keypoints_satellite.size == 0 or matches.size == 0:
            return base_metrics

        valid = (
            (matches[:, 0] >= 0)
            & (matches[:, 0] < len(keypoints_drone))
            & (matches[:, 1] >= 0)
            & (matches[:, 1] < len(keypoints_satellite))
        )
        matches = matches[valid]
        if len(matches) < 4:
            return base_metrics

        pts_drone = keypoints_drone[matches[:, 0]]
        pts_sat = keypoints_satellite[matches[:, 1]]
        homography, inlier_mask = _estimate_homography(
            pts_drone,
            pts_sat,
            self.magsac_threshold,
            self.magsac_confidence,
            self.magsac_max_iters,
        )
        inlier_count = int(inlier_mask.sum())
        base_metrics["magsac_inliers"] = inlier_count
        base_metrics["inlier_ratio"] = _format_float(inlier_count / len(matches), 6)
        if homography is None:
            return base_metrics

        base_metrics["homography_ok"] = True
        sat_geo = _read_satellite_geo(pair.satellite_meta)
        gt_lat = _meta_float(pair.drone_meta, "lat", "latitude")
        gt_lon = _meta_float(pair.drone_meta, "lon", "longitude", "lng")
        sat_h, sat_w = satellite_image.shape[:2]
        drone_h, drone_w = drone_image.shape[:2]
        center_sat = _project_points(
            homography,
            np.array([[drone_w / 2.0, drone_h / 2.0]], dtype=np.float32),
        )[0]

        if sat_geo is not None and gt_lat is not None and gt_lon is not None:
            pred_lat, pred_lon = _pixel_to_lat_lon(float(center_sat[0]), float(center_sat[1]), (sat_w, sat_h), sat_geo)
            localization_error = _haversine_m(pred_lat, pred_lon, gt_lat, gt_lon)
            base_metrics.update(
                {
                    "pred_lat": _format_float(pred_lat, 8),
                    "pred_lon": _format_float(pred_lon, 8),
                    "gt_lat": _format_float(gt_lat, 8),
                    "gt_lon": _format_float(gt_lon, 8),
                    "localization_error_m": _format_float(localization_error, 3),
                }
            )

        projected = _project_points(homography, pts_drone)
        if sat_geo is not None:
            actual_m = _pixels_to_meters(pts_sat, (sat_w, sat_h), sat_geo)
            projected_m = _pixels_to_meters(projected, (sat_w, sat_h), sat_geo)
        else:
            actual_m = pts_sat.astype(np.float32)
            projected_m = projected.astype(np.float32)
        errors_m = np.linalg.norm(projected_m - actual_m, axis=1)
        if len(errors_m):
            base_metrics.update(
                {
                    "mean_match_error_m": _format_float(float(errors_m.mean()), 3),
                    "median_match_error_m": _format_float(float(np.median(errors_m)), 3),
                    "max_match_error_m": _format_float(float(errors_m.max()), 3),
                }
            )

        return base_metrics


def _to_uint8_bgr(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array * 255.0 if array.max() <= 1.0 else array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


def _concat_images(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    height = max(left.shape[0], right.shape[0])
    width = left.shape[1] + right.shape[1]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[: left.shape[0], : left.shape[1]] = left
    canvas[: right.shape[0], left.shape[1] :] = right
    return canvas


def _collect_fieldnames(rows: List[Dict[str, Any]]) -> List[str]:
    preferred = [
        "pair",
        "drone_image",
        "satellite_image",
        "match_count",
        "magsac_inliers",
        "inlier_ratio",
        "homography_ok",
        "localization_error_m",
        "mean_match_error_m",
        "median_match_error_m",
        "max_match_error_m",
        "pred_lat",
        "pred_lon",
        "gt_lat",
        "gt_lon",
    ]
    keys = set()
    for row in rows:
        keys.update(row)
    return [key for key in preferred if key in keys] + sorted(keys - set(preferred))


def _matched_points(
    keypoints_drone: np.ndarray,
    keypoints_satellite: np.ndarray,
    matches: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if matches.size == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    valid = (
        (matches[:, 0] >= 0)
        & (matches[:, 0] < len(keypoints_drone))
        & (matches[:, 1] >= 0)
        & (matches[:, 1] < len(keypoints_satellite))
    )
    valid_matches = matches[valid]
    return keypoints_drone[valid_matches[:, 0]], keypoints_satellite[valid_matches[:, 1]]


def _draw_homography_overlay(
    canvas: np.ndarray,
    homography: np.ndarray,
    drone_shape: Tuple[int, ...],
    satellite_offset_x: int,
) -> None:
    drone_h, drone_w = drone_shape[:2]
    corners = np.array(
        [
            [0.0, 0.0],
            [drone_w - 1.0, 0.0],
            [drone_w - 1.0, drone_h - 1.0],
            [0.0, drone_h - 1.0],
        ],
        dtype=np.float32,
    )
    projected_corners = _project_points(homography, corners)
    projected_corners[:, 0] += satellite_offset_x
    poly = np.round(projected_corners).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [poly], True, (0, 255, 255), 4, cv2.LINE_AA)
    cv2.polylines(canvas, [poly], True, (0, 0, 0), 1, cv2.LINE_AA)

    center = _project_points(
        homography,
        np.array([[drone_w / 2.0, drone_h / 2.0]], dtype=np.float32),
    )[0]
    center = (int(round(center[0] + satellite_offset_x)), int(round(center[1])))
    cv2.drawMarker(
        canvas,
        center,
        (0, 0, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=34,
        thickness=4,
        line_type=cv2.LINE_AA,
    )
    cv2.circle(canvas, center, 9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "pred center",
        (center[0] + 12, center[1] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "pred center",
        (center[0] + 12, center[1] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def _estimate_homography(
    pts_drone: np.ndarray,
    pts_sat: np.ndarray,
    threshold: float,
    confidence: float,
    max_iters: int,
) -> Tuple[np.ndarray | None, np.ndarray]:
    if len(pts_drone) < 4:
        return None, np.zeros((len(pts_drone),), dtype=bool)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    homography, mask = cv2.findHomography(
        pts_drone,
        pts_sat,
        method,
        ransacReprojThreshold=threshold,
        maxIters=max_iters,
        confidence=confidence,
    )
    if homography is None or mask is None:
        return None, np.zeros((len(pts_drone),), dtype=bool)
    return homography, mask.reshape(-1).astype(bool)


def _project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    projected = cv2.perspectiveTransform(points.reshape(1, -1, 2).astype(np.float32), homography)
    return projected.reshape(-1, 2)


def _read_satellite_geo(meta: Dict[str, str]) -> Tuple[float, float, float, float] | None:
    try:
        return (
            float(meta["LT_lat_map"]),
            float(meta["LT_lon_map"]),
            float(meta["RB_lat_map"]),
            float(meta["RB_lon_map"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _meta_float(meta: Dict[str, str], *keys: str) -> float | None:
    for key in keys:
        value = meta.get(key)
        if value not in (None, ""):
            return float(value)
    return None


def _pixel_to_lat_lon(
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


def _haversine_m(lat0: float, lon0: float, lat1: float, lon1: float) -> float:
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


def _pixels_to_meters(
    points: np.ndarray,
    image_size: Tuple[int, int],
    geo: Tuple[float, float, float, float],
) -> np.ndarray:
    width, height = image_size
    lt_lat, lt_lon, rb_lat, rb_lon = geo
    meters_x = _haversine_m(lt_lat, lt_lon, lt_lat, rb_lon)
    meters_y = _haversine_m(lt_lat, lt_lon, rb_lat, lt_lon)
    result = points.astype(np.float32).copy()
    result[:, 0] = result[:, 0] / float(width) * meters_x
    result[:, 1] = result[:, 1] / float(height) * meters_y
    return result


def _format_float(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"
