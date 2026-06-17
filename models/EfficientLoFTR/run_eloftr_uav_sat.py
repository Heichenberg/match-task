#!/usr/bin/env python3
"""Run EfficientLoFTR matching for UAV-VisLoc pairs."""

from __future__ import annotations

import argparse
import csv
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch

from src.loftr import LoFTR, full_default_cfg, reparameter


DEFAULT_DATASET_ROOT = Path("/home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset")
DEFAULT_FLIGHT = "06"
DEFAULT_OUTPUT_NAME = "eloftr匹配结果"
DEFAULT_WEIGHT_PATH = Path("/home/cjr/GIT_REPO/models/EfficientLoFTR/weights/eloftr_outdoor.ckpt")


@dataclass(frozen=True)
class GeoRange:
    lt_lat: float
    lt_lon: float
    rb_lat: float
    rb_lon: float


@dataclass(frozen=True)
class SatellitePlacement:
    x: float
    y: float
    score: float


@dataclass(frozen=True)
class ResizeInfo:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int

    @property
    def scale_x_to_original(self) -> float:
        return self.original_width / float(self.resized_width)

    @property
    def scale_y_to_original(self) -> float:
        return self.original_height / float(self.resized_height)

    def describe(self) -> str:
        return (
            f"{self.original_width}x{self.original_height}"
            f" -> {self.resized_width}x{self.resized_height}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Match UAV and satellite images with EfficientLoFTR."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--flight", default=DEFAULT_FLIGHT)
    parser.add_argument("--pairs", nargs="*", default=["all"])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--weight-path", type=Path, default=DEFAULT_WEIGHT_PATH)
    parser.add_argument(
        "--satellite-map",
        type=Path,
        default=None,
        help="Full georeferenced satellite map. Defaults to satellite{flight}.tif/jpg/png.",
    )
    parser.add_argument(
        "--geo-range-csv",
        type=Path,
        default=None,
        help="CSV containing mapname,LT_lat_map,LT_lon_map,RB_lat_map,RB_lon_map.",
    )
    parser.add_argument(
        "--satellite-crop-geo-csv",
        type=Path,
        default=None,
        help="Optional per-satellite-crop georeference CSV keyed by mapname.",
    )
    parser.add_argument(
        "--map-name",
        default=None,
        help="mapname key to read from the geo range CSV. Defaults to satellite map basename.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device. auto uses CUDA when available.",
    )
    parser.add_argument(
        "--rotate-uav-by-phi",
        action="store_true",
        help="Rotate UAV images by -Phi before matching so yaw is normalized to 0 degrees.",
    )
    parser.add_argument(
        "--enhance-point-line",
        action="store_true",
        help="Apply CLAHE plus point/line structural enhancement before EfficientLoFTR.",
    )
    parser.add_argument("--phi-field", choices=("Phi1", "Phi2"), default="Phi1")
    parser.add_argument("--magsac-threshold", type=float, default=5.0)
    parser.add_argument("--magsac-confidence", type=float, default=0.999)
    parser.add_argument("--magsac-max-iters", type=int, default=10000)
    parser.add_argument("--template-scale", type=float, default=0.125)
    parser.add_argument("--template-refine-margin", type=int, default=160)
    parser.add_argument(
        "--max-long-edge",
        type=int,
        default=None,
        help=(
            "Optionally downscale images before the /32 resize so the long edge "
            "does not exceed this value. By default, only the official /32 resize is used."
        ),
    )
    parser.add_argument("--vis-max-height", type=int, default=1150)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def read_csv_by_key(path: Path, key: str) -> Dict[str, dict]:
    with path.open(newline="") as f:
        return {row[key]: row for row in csv.DictReader(f)}


def read_geo_range(path: Path, map_name: str) -> GeoRange:
    rows = read_csv_by_key(path, "mapname")
    if map_name not in rows:
        raise KeyError(f"Cannot find {map_name} in {path}")
    row = rows[map_name]
    return GeoRange(
        lt_lat=float(row["LT_lat_map"]),
        lt_lon=float(row["LT_lon_map"]),
        rb_lat=float(row["RB_lat_map"]),
        rb_lon=float(row["RB_lon_map"]),
    )


def read_optional_geo_ranges(path: Path) -> Dict[str, GeoRange]:
    if not path.exists():
        return {}
    rows = read_csv_by_key(path, "mapname")
    return {
        name: GeoRange(
            lt_lat=float(row["LT_lat_map"]),
            lt_lon=float(row["LT_lon_map"]),
            rb_lat=float(row["RB_lat_map"]),
            rb_lon=float(row["RB_lon_map"]),
        )
        for name, row in rows.items()
    }


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise IOError(f"Could not read image: {path}")
    return image


def resolve_pairs(pair_args: List[str], satellite_dir: Path) -> List[str]:
    if len(pair_args) == 1 and pair_args[0].lower() == "all":
        suffixes = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        return sorted(
            path.name
            for path in satellite_dir.iterdir()
            if path.is_file() and path.suffix.lower() in suffixes
        )
    return pair_args


def resolve_existing_path(candidates: Iterable[Path], label: str) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    checked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Cannot find {label}. Checked: {checked}")


def to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def resize_to_multiple_of_32(
    image: np.ndarray,
    max_long_edge: Optional[int] = None,
) -> Tuple[np.ndarray, ResizeInfo]:
    height, width = image.shape[:2]
    target_width = width
    target_height = height
    if max_long_edge is not None and max(width, height) > max_long_edge:
        scale = max_long_edge / float(max(width, height))
        target_width = int(round(width * scale))
        target_height = int(round(height * scale))
    resized_width = target_width // 32 * 32
    resized_height = target_height // 32 * 32
    if resized_width <= 0 or resized_height <= 0:
        raise ValueError(f"Image is too small for /32 resize: {width}x{height}")
    resized = cv2.resize(image, (resized_width, resized_height))
    return resized, ResizeInfo(width, height, resized_width, resized_height)


def points_to_original(points: np.ndarray, info: ResizeInfo) -> np.ndarray:
    result = points.astype(np.float32).copy()
    if len(result):
        result[:, 0] *= info.scale_x_to_original
        result[:, 1] *= info.scale_y_to_original
    return result


def rotate_image_keep_size(image: np.ndarray, angle_deg: float) -> np.ndarray:
    height, width = image.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def enhance_point_line(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    base = clahe.apply(gray)

    median = float(np.median(base))
    lower = int(max(0, 0.66 * median))
    upper = int(min(255, 1.33 * median))
    if upper <= lower:
        lower, upper = 50, 150
    edges = cv2.Canny(base, lower, upper, apertureSize=3, L2gradient=True)

    line_mask = np.zeros_like(base)
    lines_drawn = False
    if hasattr(cv2, "createLineSegmentDetector"):
        try:
            detector = cv2.createLineSegmentDetector(0)
            lines = detector.detect(base)[0]
            if lines is not None:
                for line in lines[:, 0]:
                    x0, y0, x1, y1 = np.round(line).astype(int)
                    cv2.line(line_mask, (x0, y0), (x1, y1), 255, 1, cv2.LINE_AA)
                lines_drawn = True
        except cv2.error:
            lines_drawn = False
    if not lines_drawn:
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=60,
            minLineLength=35,
            maxLineGap=8,
        )
        if lines is not None:
            for x0, y0, x1, y1 in lines[:, 0]:
                cv2.line(line_mask, (x0, y0), (x1, y1), 255, 1, cv2.LINE_AA)

    point_mask = np.zeros_like(base)
    max_corners = max(250, min(5000, base.size // 900))
    corners = cv2.goodFeaturesToTrack(
        base,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=5,
        useHarrisDetector=False,
    )
    if corners is not None:
        for point in corners.reshape(-1, 2):
            x, y = np.round(point).astype(int)
            cv2.circle(point_mask, (x, y), 2, 255, -1, cv2.LINE_AA)

    structure = cv2.max(edges, line_mask)
    structure = cv2.max(structure, point_mask)
    enhanced = cv2.addWeighted(base, 0.86, structure, 0.36, 0)
    return cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def find_satellite_placement(
    satellite_map: np.ndarray,
    satellite_crop: np.ndarray,
    scale: float,
    refine_margin: int,
) -> SatellitePlacement:
    big_gray = cv2.cvtColor(satellite_map, cv2.COLOR_RGB2GRAY)
    crop_gray = cv2.cvtColor(satellite_crop, cv2.COLOR_RGB2GRAY)
    if crop_gray.shape[0] > big_gray.shape[0] or crop_gray.shape[1] > big_gray.shape[1]:
        raise ValueError(
            f"Satellite crop {crop_gray.shape[1]}x{crop_gray.shape[0]} is larger "
            f"than map {big_gray.shape[1]}x{big_gray.shape[0]}"
        )

    small_big = cv2.resize(big_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_crop = cv2.resize(
        crop_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    coarse_result = cv2.matchTemplate(small_big, small_crop, cv2.TM_CCOEFF_NORMED)
    _, _, _, coarse_loc = cv2.minMaxLoc(coarse_result)

    coarse_x = int(round(coarse_loc[0] / scale))
    coarse_y = int(round(coarse_loc[1] / scale))
    crop_h, crop_w = crop_gray.shape[:2]
    map_h, map_w = big_gray.shape[:2]

    x0 = max(0, coarse_x - refine_margin)
    y0 = max(0, coarse_y - refine_margin)
    x1 = min(map_w, coarse_x + crop_w + refine_margin)
    y1 = min(map_h, coarse_y + crop_h + refine_margin)
    roi = big_gray[y0:y1, x0:x1]

    if roi.shape[0] < crop_h or roi.shape[1] < crop_w:
        _, score, _, _ = cv2.minMaxLoc(coarse_result)
        return SatellitePlacement(float(coarse_x), float(coarse_y), float(score))

    refined_result = cv2.matchTemplate(roi, crop_gray, cv2.TM_CCOEFF_NORMED)
    _, score, _, refined_loc = cv2.minMaxLoc(refined_result)
    return SatellitePlacement(float(x0 + refined_loc[0]), float(y0 + refined_loc[1]), float(score))


def pixel_to_lat_lon(
    x: float,
    y: float,
    image_size: Tuple[int, int],
    geo_range: GeoRange,
) -> Tuple[float, float]:
    width, height = image_size
    lat = geo_range.lt_lat + (geo_range.rb_lat - geo_range.lt_lat) * y / height
    lon = geo_range.lt_lon + (geo_range.rb_lon - geo_range.lt_lon) * x / width
    return lat, lon


def lat_lon_to_pixel(
    lat: float,
    lon: float,
    image_size: Tuple[int, int],
    geo_range: GeoRange,
) -> Tuple[float, float]:
    width, height = image_size
    y = (lat - geo_range.lt_lat) * height / (geo_range.rb_lat - geo_range.lt_lat)
    x = (lon - geo_range.lt_lon) * width / (geo_range.rb_lon - geo_range.lt_lon)
    return x, y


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


def estimate_homography(
    pts_drone: np.ndarray,
    pts_sat: np.ndarray,
    threshold: float,
    confidence: float,
    max_iters: int,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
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


def project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    projected = cv2.perspectiveTransform(points.reshape(1, -1, 2).astype(np.float32), homography)
    return projected.reshape(-1, 2)


def scale_image_for_vis(image: np.ndarray, max_height: int) -> Tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, max_height / float(height))
    if scale == 1.0:
        return image.copy(), 1.0
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def draw_label_panel(canvas: np.ndarray, lines: Iterable[str]) -> None:
    line_list = list(lines)
    if not line_list:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    line_height = 25
    pad = 12
    panel_h = pad * 2 + line_height * len(line_list)
    panel_w = min(canvas.shape[1] - 20, 1080)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.68, canvas, 0.32, 0, canvas)
    for i, line in enumerate(line_list):
        y = 10 + pad + 18 + i * line_height
        cv2.putText(canvas, line, (22, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def confidence_to_bgr(confidence: float, min_conf: float, max_conf: float) -> Tuple[int, int, int]:
    if not math.isfinite(confidence):
        t = 0.0
    elif max_conf <= min_conf:
        t = 1.0
    else:
        t = (confidence - min_conf) / (max_conf - min_conf)
    t = min(1.0, max(0.0, t))
    return (int(255 * (1.0 - t)), int(180 * t + 40), int(255 * t))


def make_visualization(
    drone_rgb: np.ndarray,
    sat_rgb: np.ndarray,
    pts_drone: np.ndarray,
    pts_sat: np.ndarray,
    confidences: np.ndarray,
    inlier_mask: np.ndarray,
    homography: Optional[np.ndarray],
    gt_sat_center: Optional[np.ndarray],
    text_lines: List[str],
    output_path: Path,
    max_height: int,
    seed: int,
) -> None:
    drone_vis, drone_scale = scale_image_for_vis(drone_rgb, max_height)
    sat_vis, sat_scale = scale_image_for_vis(sat_rgb, max_height)
    gap = 24
    height = max(drone_vis.shape[0], sat_vis.shape[0])
    width = drone_vis.shape[1] + gap + sat_vis.shape[1]
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    canvas[: drone_vis.shape[0], : drone_vis.shape[1]] = drone_vis
    sat_x0 = drone_vis.shape[1] + gap
    canvas[: sat_vis.shape[0], sat_x0 : sat_x0 + sat_vis.shape[1]] = sat_vis

    rng = np.random.default_rng(seed)
    order = np.arange(len(pts_drone))
    if len(order) > 0:
        rng.shuffle(order)
    min_conf = float(np.min(confidences)) if len(confidences) else 0.0
    max_conf = float(np.max(confidences)) if len(confidences) else 1.0

    pts0 = pts_drone.copy()
    pts1 = pts_sat.copy()
    pts0[:, 0] *= drone_scale
    pts0[:, 1] *= drone_scale
    pts1[:, 0] = pts1[:, 0] * sat_scale + sat_x0
    pts1[:, 1] *= sat_scale

    for idx in order:
        color = confidence_to_bgr(float(confidences[idx]), min_conf, max_conf)
        thickness = 1
        if idx < len(inlier_mask) and inlier_mask[idx]:
            color = (35, 220, 65)
            thickness = 2
        p0 = tuple(np.round(pts0[idx]).astype(int))
        p1 = tuple(np.round(pts1[idx]).astype(int))
        cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)
        cv2.circle(canvas, p0, 2, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 2, color, -1, cv2.LINE_AA)

    if homography is not None:
        h, w = drone_rgb.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        center = np.array([[w / 2.0, h / 2.0]], dtype=np.float32)
        sat_corners = project_points(homography, corners)
        sat_center = project_points(homography, center)[0]
        draw_corners = sat_corners.copy()
        draw_corners[:, 0] = draw_corners[:, 0] * sat_scale + sat_x0
        draw_corners[:, 1] *= sat_scale
        draw_center = (
            int(round(sat_center[0] * sat_scale + sat_x0)),
            int(round(sat_center[1] * sat_scale)),
        )
        cv2.polylines(
            canvas,
            [np.round(draw_corners).astype(np.int32)],
            isClosed=True,
            color=(255, 70, 35),
            thickness=3,
            lineType=cv2.LINE_AA,
        )
        cv2.drawMarker(
            canvas,
            draw_center,
            (255, 0, 0),
            markerType=cv2.MARKER_CROSS,
            markerSize=24,
            thickness=3,
            line_type=cv2.LINE_AA,
        )

    if gt_sat_center is not None:
        gt_draw = (
            int(round(gt_sat_center[0] * sat_scale + sat_x0)),
            int(round(gt_sat_center[1] * sat_scale)),
        )
        cv2.drawMarker(
            canvas,
            gt_draw,
            (0, 120, 255),
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=28,
            thickness=3,
            line_type=cv2.LINE_AA,
        )
        cv2.circle(canvas, gt_draw, 13, (0, 120, 255), 2, cv2.LINE_AA)

    draw_label_panel(canvas, text_lines)
    cv2.imwrite(str(output_path), to_bgr(canvas))


def format_float(value: Optional[float], digits: int = 8) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def format_optional_meters(value: Optional[float]) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.3f}"


def image_to_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(image)[None][None].float().to(device) / 255.0


def load_matcher(weight_path: Path, device: torch.device) -> LoFTR:
    matcher = LoFTR(config=deepcopy(full_default_cfg))
    checkpoint = torch.load(str(weight_path), map_location=device)
    matcher.load_state_dict(checkpoint["state_dict"])
    matcher = reparameter(matcher)
    return matcher.eval().to(device)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def match_pair(
    matcher: LoFTR,
    drone_gray: np.ndarray,
    sat_gray: np.ndarray,
    device: torch.device,
    max_long_edge: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, ResizeInfo, ResizeInfo]:
    drone_resized, drone_info = resize_to_multiple_of_32(drone_gray, max_long_edge)
    sat_resized, sat_info = resize_to_multiple_of_32(sat_gray, max_long_edge)
    batch = {
        "image0": image_to_tensor(drone_resized, device),
        "image1": image_to_tensor(sat_resized, device),
    }
    with torch.no_grad():
        matcher(batch)
    mkpts0 = batch["mkpts0_f"].detach().cpu().numpy()
    mkpts1 = batch["mkpts1_f"].detach().cpu().numpy()
    mconf = batch["mconf"].detach().cpu().numpy()
    return (
        points_to_original(mkpts0, drone_info),
        points_to_original(mkpts1, sat_info),
        mconf.astype(np.float32),
        drone_info,
        sat_info,
    )


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    flight_root = args.dataset_root / args.flight
    drone_dir = flight_root / "drone"
    sat_dir = flight_root / "satellite"
    output_dir = args.output_dir or (flight_root / DEFAULT_OUTPUT_NAME)
    output_dir.mkdir(parents=True, exist_ok=True)

    crop_geo_csv = args.satellite_crop_geo_csv or (flight_root / f"{args.flight}_satellite.csv")
    crop_geo_ranges = read_optional_geo_ranges(crop_geo_csv)
    if crop_geo_ranges:
        print(f"Loaded per-crop satellite georeference: {crop_geo_csv}")

    satellite_map: Optional[np.ndarray] = None
    geo_range: Optional[GeoRange] = None
    map_h = 0
    map_w = 0
    satellite_map_candidates = [
        flight_root / f"satellite{args.flight}.tif",
        flight_root / f"satellite{args.flight}.jpg",
        flight_root / f"satellite{args.flight}.png",
        flight_root / f"satellite{args.flight}.jpeg",
    ]
    if args.satellite_map is not None:
        satellite_map_path = args.satellite_map
    else:
        satellite_map_path = next((path for path in satellite_map_candidates if path.exists()), None)
    if satellite_map_path is not None:
        satellite_map = read_rgb(satellite_map_path)
        map_h, map_w = satellite_map.shape[:2]
        geo_range_csv = args.geo_range_csv or resolve_existing_path(
            [
                flight_root / f"satellite{args.flight}_coordinates_range.csv",
                args.dataset_root / "satellite_ coordinates_range.csv",
            ],
            "geo range CSV",
        )
        map_name = args.map_name or satellite_map_path.name
        geo_range = read_geo_range(
            geo_range_csv,
            map_name,
        )
    elif not crop_geo_ranges:
        checked = ", ".join(str(path) for path in satellite_map_candidates)
        raise FileNotFoundError(
            "Cannot find satellite map and no per-crop georeference is available. "
            f"Checked: {checked}; crop CSV: {crop_geo_csv}"
        )
    drone_rows = read_csv_by_key(flight_root / f"{args.flight}.csv", "filename")
    pair_names = resolve_pairs(args.pairs, sat_dir)
    if not pair_names:
        raise ValueError(f"No satellite images found in {sat_dir}")

    device = resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Loading EfficientLoFTR weights: {args.weight_path}")
    matcher = load_matcher(args.weight_path, device)

    fieldnames = [
        "pair",
        "drone_image",
        "satellite_image",
        "phi_field",
        "phi_deg",
        "uav_rotation_deg",
        "point_line_enhanced",
        "satellite_center_error_m",
        "drone_resize",
        "satellite_resize",
        "eloftr_matches",
        "magsac_inliers",
        "inlier_ratio",
        "mean_confidence",
        "median_confidence",
        "pred_lat",
        "pred_lon",
        "gt_lat",
        "gt_lon",
        "center_error_m",
        "homography_ok",
        "output_image",
    ]
    summary_rows: List[dict] = []

    for pair_name in pair_names:
        print(f"Processing {pair_name} ...")
        drone_path = drone_dir / pair_name
        sat_path = sat_dir / pair_name
        if not drone_path.exists():
            raise FileNotFoundError(drone_path)
        if not sat_path.exists():
            raise FileNotFoundError(sat_path)
        if pair_name not in drone_rows:
            raise KeyError(f"{pair_name} missing in {flight_root / f'{args.flight}.csv'}")

        drone_rgb = read_rgb(drone_path)
        sat_rgb = read_rgb(sat_path)
        drone_gray = read_gray(drone_path)
        sat_gray = read_gray(sat_path)
        phi_deg = float(drone_rows[pair_name][args.phi_field])
        uav_rotation_deg = -phi_deg if args.rotate_uav_by_phi else 0.0
        match_drone_rgb = (
            rotate_image_keep_size(drone_rgb, uav_rotation_deg)
            if args.rotate_uav_by_phi
            else drone_rgb
        )
        match_drone_gray = (
            rotate_image_keep_size(drone_gray, uav_rotation_deg)
            if args.rotate_uav_by_phi
            else drone_gray
        )
        match_sat_gray = sat_gray
        vis_drone_rgb = match_drone_rgb
        vis_sat_rgb = sat_rgb
        if args.enhance_point_line:
            match_drone_gray = enhance_point_line(match_drone_gray)
            match_sat_gray = enhance_point_line(match_sat_gray)
            vis_drone_rgb = cv2.cvtColor(match_drone_gray, cv2.COLOR_GRAY2RGB)
            vis_sat_rgb = cv2.cvtColor(match_sat_gray, cv2.COLOR_GRAY2RGB)

        gt_lat = float(drone_rows[pair_name]["lat"])
        gt_lon = float(drone_rows[pair_name]["lon"])
        placement: Optional[SatellitePlacement] = None
        gt_sat_center: Optional[np.ndarray] = None
        satellite_center_error: Optional[float] = None
        crop_geo_range = crop_geo_ranges.get(pair_name)
        if crop_geo_range is not None:
            sat_h, sat_w = sat_rgb.shape[:2]
            gt_sat_center = np.array(
                lat_lon_to_pixel(gt_lat, gt_lon, (sat_w, sat_h), crop_geo_range),
                dtype=np.float32,
            )
            sat_center_lat, sat_center_lon = pixel_to_lat_lon(
                sat_w / 2.0,
                sat_h / 2.0,
                (sat_w, sat_h),
                crop_geo_range,
            )
            satellite_center_error = haversine_m(
                sat_center_lat,
                sat_center_lon,
                gt_lat,
                gt_lon,
            )
        try:
            if crop_geo_range is None and satellite_map is not None and geo_range is not None:
                placement = find_satellite_placement(
                    satellite_map,
                    sat_rgb,
                    args.template_scale,
                    args.template_refine_margin,
                )
                gt_map_x, gt_map_y = lat_lon_to_pixel(gt_lat, gt_lon, (map_w, map_h), geo_range)
                gt_sat_center = np.array(
                    [gt_map_x - placement.x, gt_map_y - placement.y],
                    dtype=np.float32,
                )
                sat_h, sat_w = sat_rgb.shape[:2]
                sat_center_lat, sat_center_lon = pixel_to_lat_lon(
                    placement.x + sat_w / 2.0,
                    placement.y + sat_h / 2.0,
                    (map_w, map_h),
                    geo_range,
                )
                satellite_center_error = haversine_m(
                    sat_center_lat,
                    sat_center_lon,
                    gt_lat,
                    gt_lon,
                )
        except ValueError as exc:
            print(f"  skipping map geolocation for {pair_name}: {exc}")

        pts_drone, pts_sat, confidences, drone_info, sat_info = match_pair(
            matcher,
            match_drone_gray,
            match_sat_gray,
            device,
            args.max_long_edge,
        )

        homography, inlier_mask = estimate_homography(
            pts_drone,
            pts_sat,
            args.magsac_threshold,
            args.magsac_confidence,
            args.magsac_max_iters,
        )
        homography_ok = homography is not None
        inliers = int(inlier_mask.sum())
        inlier_ratio = inliers / len(pts_drone) if len(pts_drone) else 0.0

        pred_lat = None
        pred_lon = None
        center_error = None
        if homography_ok and crop_geo_range is not None:
            h, w = match_drone_rgb.shape[:2]
            center_sat = project_points(
                homography,
                np.array([[w / 2.0, h / 2.0]], dtype=np.float32),
            )[0]
            sat_h, sat_w = sat_rgb.shape[:2]
            pred_lat, pred_lon = pixel_to_lat_lon(
                float(center_sat[0]),
                float(center_sat[1]),
                (sat_w, sat_h),
                crop_geo_range,
            )
            center_error = haversine_m(pred_lat, pred_lon, gt_lat, gt_lon)
        elif homography_ok and placement is not None:
            h, w = match_drone_rgb.shape[:2]
            center_sat = project_points(
                homography,
                np.array([[w / 2.0, h / 2.0]], dtype=np.float32),
            )[0]
            map_x = placement.x + float(center_sat[0])
            map_y = placement.y + float(center_sat[1])
            pred_lat, pred_lon = pixel_to_lat_lon(map_x, map_y, (map_w, map_h), geo_range)
            center_error = haversine_m(pred_lat, pred_lon, gt_lat, gt_lon)

        output_path = output_dir / f"{Path(pair_name).stem}_eloftr_matches.jpg"
        mean_conf = float(np.mean(confidences)) if len(confidences) else float("nan")
        median_conf = float(np.median(confidences)) if len(confidences) else float("nan")
        placement_text = (
            f"template score: {placement.score:.4f}"
            if placement is not None
            else (
                "per-crop geolocation"
                if crop_geo_range is not None
                else "map geolocation: skipped"
            )
        )
        satellite_center_text = (
            f"{satellite_center_error:.2f} m | GT marker: blue"
            if satellite_center_error is not None
            else "unavailable"
        )
        text_lines = [
            f"pair: {pair_name} | {placement_text}",
            f"{args.phi_field}: {phi_deg:.3f} deg | UAV rotation: {uav_rotation_deg:.3f} deg",
            f"Point/line enhancement: {args.enhance_point_line}",
            f"Satellite center vs GT: {satellite_center_text}",
            f"ELoFTR resize drone/satellite: {drone_info.describe()} / {sat_info.describe()}",
            f"ELoFTR matches: {len(pts_drone)} | MAGSAC++ inliers: {inliers} ({inlier_ratio:.2%})",
            f"GT center lat/lon: {gt_lat:.8f}, {gt_lon:.8f}",
        ]
        if homography_ok and pred_lat is not None and pred_lon is not None:
            text_lines.append(f"Pred center lat/lon: {pred_lat:.8f}, {pred_lon:.8f}")
            text_lines.append(f"Center error: {center_error:.2f} m")
        elif homography_ok:
            text_lines.append("Homography OK: center marker shown; map lat/lon unavailable")
        else:
            text_lines.append("Homography failed: predicted lat/lon unavailable")

        make_visualization(
            vis_drone_rgb,
            vis_sat_rgb,
            pts_drone,
            pts_sat,
            confidences,
            inlier_mask,
            homography,
            gt_sat_center,
            text_lines,
            output_path,
            args.vis_max_height,
            args.seed,
        )

        summary_rows.append(
            {
                "pair": pair_name,
                "drone_image": str(drone_path),
                "satellite_image": str(sat_path),
                "phi_field": args.phi_field,
                "phi_deg": f"{phi_deg:.6f}",
                "uav_rotation_deg": f"{uav_rotation_deg:.6f}",
                "point_line_enhanced": str(args.enhance_point_line),
                "satellite_center_error_m": format_optional_meters(satellite_center_error),
                "drone_resize": drone_info.describe(),
                "satellite_resize": sat_info.describe(),
                "eloftr_matches": len(pts_drone),
                "magsac_inliers": inliers,
                "inlier_ratio": f"{inlier_ratio:.6f}",
                "mean_confidence": format_float(mean_conf, 6),
                "median_confidence": format_float(median_conf, 6),
                "pred_lat": format_float(pred_lat),
                "pred_lon": format_float(pred_lon),
                "gt_lat": f"{gt_lat:.8f}",
                "gt_lon": f"{gt_lon:.8f}",
                "center_error_m": "" if center_error is None else f"{center_error:.3f}",
                "homography_ok": str(homography_ok),
                "output_image": str(output_path),
            }
        )
        print(
            f"  matches={len(pts_drone)} inliers={inliers} "
            f"error_m={summary_rows[-1]['center_error_m'] or 'NA'}"
        )

    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
