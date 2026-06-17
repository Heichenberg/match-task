#!/usr/bin/env python3
"""Run SuperPoint + LightGlue matching for UAV-VisLoc flight 06 pairs."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch

from lightglue import LightGlue, SuperPoint
from lightglue.utils import load_image, numpy_image_to_torch, rbd


DEFAULT_DATASET_ROOT = Path("/home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset")
DEFAULT_FLIGHT = "06"
DEFAULT_PAIRS = ("06_0016.JPG", "06_0026.JPG", "06_0110.JPG", "06_0111.JPG")
DEFAULT_OUTPUT_NAME = "SP+LG匹配结果"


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Match UAV and satellite images with SuperPoint + LightGlue."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--flight", default=DEFAULT_FLIGHT)
    parser.add_argument("--pairs", nargs="*", default=list(DEFAULT_PAIRS))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--rotate-uav-by-phi",
        action="store_true",
        help="Rotate UAV images by -Phi before matching so yaw is normalized to 0 degrees.",
    )
    parser.add_argument(
        "--phi-field",
        choices=("Phi1", "Phi2"),
        default="Phi1",
        help="Yaw field used by --rotate-uav-by-phi. Phi1 has higher confidence in UAV-VisLoc.",
    )
    parser.add_argument("--max-num-keypoints", type=int, default=4096)
    parser.add_argument("--magsac-threshold", type=float, default=5.0)
    parser.add_argument("--magsac-confidence", type=float, default=0.999)
    parser.add_argument("--magsac-max-iters", type=int, default=10000)
    parser.add_argument("--template-scale", type=float, default=0.125)
    parser.add_argument("--template-refine-margin", type=int, default=160)
    parser.add_argument(
        "--crop-missing-satellites",
        action="store_true",
        help="Crop missing same-name satellite JPGs from the full satellite map.",
    )
    parser.add_argument(
        "--crop-size",
        nargs=2,
        type=int,
        metavar=("WIDTH", "HEIGHT"),
        default=(1191, 1006),
        help="Satellite crop size used when --crop-missing-satellites is set.",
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


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resolve_pairs(pair_args: List[str], satellite_dir: Path) -> List[str]:
    if len(pair_args) == 1 and pair_args[0].lower() == "all":
        return sorted(path.name for path in satellite_dir.glob("*.JPG"))
    return pair_args


def to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def find_satellite_placement(
    satellite_map: np.ndarray,
    satellite_crop: np.ndarray,
    scale: float,
    refine_margin: int,
) -> SatellitePlacement:
    big_gray = cv2.cvtColor(satellite_map, cv2.COLOR_RGB2GRAY)
    crop_gray = cv2.cvtColor(satellite_crop, cv2.COLOR_RGB2GRAY)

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
        refined_result = coarse_result
        _, score, _, refined_loc = cv2.minMaxLoc(refined_result)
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


def crop_satellite_patch(
    satellite_map: np.ndarray,
    center_x: float,
    center_y: float,
    crop_size: Tuple[int, int],
) -> Tuple[np.ndarray, SatellitePlacement]:
    crop_w, crop_h = crop_size
    map_h, map_w = satellite_map.shape[:2]
    x0 = int(round(center_x - crop_w / 2.0))
    y0 = int(round(center_y - crop_h / 2.0))
    x0 = min(max(0, x0), map_w - crop_w)
    y0 = min(max(0, y0), map_h - crop_h)
    x1 = x0 + crop_w
    y1 = y0 + crop_h
    if x0 < 0 or y0 < 0 or x1 > map_w or y1 > map_h:
        raise ValueError(
            f"Crop size {crop_w}x{crop_h} is larger than satellite map {map_w}x{map_h}"
        )
    return satellite_map[y0:y1, x0:x1].copy(), SatellitePlacement(float(x0), float(y0), 1.0)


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


def tensor_points(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float32)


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
    panel_w = min(canvas.shape[1] - 20, 980)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.68, canvas, 0.32, 0, canvas)
    for i, line in enumerate(line_list):
        y = 10 + pad + 18 + i * line_height
        cv2.putText(canvas, line, (22, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def make_visualization(
    drone_rgb: np.ndarray,
    sat_rgb: np.ndarray,
    pts_drone: np.ndarray,
    pts_sat: np.ndarray,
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

    pts0 = pts_drone.copy()
    pts1 = pts_sat.copy()
    pts0[:, 0] *= drone_scale
    pts0[:, 1] *= drone_scale
    pts1[:, 0] = pts1[:, 0] * sat_scale + sat_x0
    pts1[:, 1] *= sat_scale

    for idx in order:
        color = (55, 55, 55)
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


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    flight_root = args.dataset_root / args.flight
    drone_dir = flight_root / "drone"
    sat_dir = flight_root / "satellite"
    output_dir = args.output_dir or (flight_root / DEFAULT_OUTPUT_NAME)
    output_dir.mkdir(parents=True, exist_ok=True)

    satellite_map_path = flight_root / f"satellite{args.flight}.tif"
    satellite_map = read_rgb(satellite_map_path)
    map_h, map_w = satellite_map.shape[:2]
    geo_range = read_geo_range(
        args.dataset_root / "satellite_ coordinates_range.csv",
        f"satellite{args.flight}.tif",
    )
    drone_rows = read_csv_by_key(flight_root / f"{args.flight}.csv", "filename")
    pair_names = resolve_pairs(args.pairs, sat_dir)
    if not pair_names:
        raise ValueError(f"No satellite JPGs found in {sat_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    extractor = SuperPoint(max_num_keypoints=args.max_num_keypoints).eval().to(device)
    matcher = LightGlue(features="superpoint").eval().to(device)

    summary_rows: List[dict] = []
    fieldnames = [
        "pair",
        "drone_image",
        "satellite_image",
        "phi_field",
        "phi_deg",
        "uav_rotation_deg",
        "satellite_center_error_m",
        "sp_drone_keypoints",
        "sp_satellite_keypoints",
        "lg_matches",
        "magsac_inliers",
        "inlier_ratio",
        "pred_lat",
        "pred_lon",
        "gt_lat",
        "gt_lon",
        "center_error_m",
        "homography_ok",
        "output_image",
    ]

    for pair_name in pair_names:
        print(f"Processing {pair_name} ...")
        drone_path = drone_dir / pair_name
        sat_path = sat_dir / pair_name
        if not drone_path.exists():
            raise FileNotFoundError(drone_path)
        if pair_name not in drone_rows:
            raise KeyError(f"{pair_name} missing in {flight_root / f'{args.flight}.csv'}")
        if not sat_path.exists() and args.crop_missing_satellites:
            gt_lat_for_crop = float(drone_rows[pair_name]["lat"])
            gt_lon_for_crop = float(drone_rows[pair_name]["lon"])
            center_x, center_y = lat_lon_to_pixel(
                gt_lat_for_crop,
                gt_lon_for_crop,
                (map_w, map_h),
                geo_range,
            )
            sat_crop, crop_placement = crop_satellite_patch(
                satellite_map,
                center_x,
                center_y,
                tuple(args.crop_size),
            )
            sat_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(sat_path), to_bgr(sat_crop))
            print(
                f"  cropped satellite patch at x={crop_placement.x:.1f}, "
                f"y={crop_placement.y:.1f}: {sat_path}"
            )
        if not sat_path.exists():
            raise FileNotFoundError(sat_path)

        drone_rgb = read_rgb(drone_path)
        sat_rgb = read_rgb(sat_path)
        phi_deg = float(drone_rows[pair_name][args.phi_field])
        uav_rotation_deg = -phi_deg if args.rotate_uav_by_phi else 0.0
        match_drone_rgb = (
            rotate_image_keep_size(drone_rgb, uav_rotation_deg)
            if args.rotate_uav_by_phi
            else drone_rgb
        )
        placement = find_satellite_placement(
            satellite_map,
            sat_rgb,
            args.template_scale,
            args.template_refine_margin,
        )
        gt_lat = float(drone_rows[pair_name]["lat"])
        gt_lon = float(drone_rows[pair_name]["lon"])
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

        image0 = numpy_image_to_torch(match_drone_rgb).to(device)
        image1 = load_image(sat_path).to(device)
        with torch.inference_mode():
            feats0 = extractor.extract(image0)
            feats1 = extractor.extract(image1)
            matches01 = matcher({"image0": feats0, "image1": feats1})
            feats0, feats1, matches01 = [rbd(x) for x in (feats0, feats1, matches01)]

        keypoints0 = tensor_points(feats0["keypoints"])
        keypoints1 = tensor_points(feats1["keypoints"])
        matches = matches01["matches"].detach().cpu().numpy()
        pts_drone = keypoints0[matches[:, 0]] if len(matches) else np.empty((0, 2), np.float32)
        pts_sat = keypoints1[matches[:, 1]] if len(matches) else np.empty((0, 2), np.float32)

        homography, inlier_mask = estimate_homography(
            pts_drone,
            pts_sat,
            args.magsac_threshold,
            args.magsac_confidence,
            args.magsac_max_iters,
        )
        homography_ok = homography is not None
        inliers = int(inlier_mask.sum())
        inlier_ratio = inliers / len(matches) if len(matches) else 0.0

        pred_lat = None
        pred_lon = None
        center_error = None
        if homography_ok:
            h, w = match_drone_rgb.shape[:2]
            center_sat = project_points(
                homography,
                np.array([[w / 2.0, h / 2.0]], dtype=np.float32),
            )[0]
            map_x = placement.x + float(center_sat[0])
            map_y = placement.y + float(center_sat[1])
            pred_lat, pred_lon = pixel_to_lat_lon(map_x, map_y, (map_w, map_h), geo_range)
            center_error = haversine_m(pred_lat, pred_lon, gt_lat, gt_lon)

        output_path = output_dir / f"{Path(pair_name).stem}_sp_lg_matches.jpg"
        text_lines = [
            f"pair: {pair_name} | template score: {placement.score:.4f}",
            f"{args.phi_field}: {phi_deg:.3f} deg | UAV rotation: {uav_rotation_deg:.3f} deg",
            f"Satellite center vs GT: {satellite_center_error:.2f} m | GT marker: blue",
            f"SP keypoints drone/satellite: {len(keypoints0)} / {len(keypoints1)}",
            f"LG matches: {len(matches)} | MAGSAC++ inliers: {inliers} ({inlier_ratio:.2%})",
            f"GT center lat/lon: {gt_lat:.8f}, {gt_lon:.8f}",
        ]
        if homography_ok and pred_lat is not None and pred_lon is not None:
            text_lines.append(f"Pred center lat/lon: {pred_lat:.8f}, {pred_lon:.8f}")
            text_lines.append(f"Center error: {center_error:.2f} m")
        else:
            text_lines.append("Homography failed: predicted lat/lon unavailable")

        make_visualization(
            match_drone_rgb,
            sat_rgb,
            pts_drone,
            pts_sat,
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
                "satellite_center_error_m": f"{satellite_center_error:.3f}",
                "sp_drone_keypoints": len(keypoints0),
                "sp_satellite_keypoints": len(keypoints1),
                "lg_matches": len(matches),
                "magsac_inliers": inliers,
                "inlier_ratio": f"{inlier_ratio:.6f}",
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
            f"  matches={len(matches)} inliers={inliers} "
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
