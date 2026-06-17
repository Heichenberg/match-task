#!/usr/bin/env python3
"""Match one DNG UAV image to one GeoTIFF map with SuperPoint + LightGlue."""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import matplotlib
import rawpy

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from lightglue import LightGlue, SuperPoint
from lightglue.utils import numpy_image_to_torch, rbd


DEFAULT_DNG = Path(
    "/home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset/12/drone/"
    "DJI_20260612180944_0064_D.DNG"
)
DEFAULT_GEOTIFF = Path("/home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset/12/guoyuanlu.tif")
DEFAULT_CSV = Path("/home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset/12/12.csv")
DEFAULT_OUTPUT_DIR = Path(
    "/home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset/12/SP+LG匹配结果"
)
WEB_MERCATOR_RADIUS_M = 6378137.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dng", type=Path, default=DEFAULT_DNG)
    parser.add_argument("--geotiff", type=Path, default=DEFAULT_GEOTIFF)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-num-keypoints", type=int, default=4096)
    parser.add_argument("--magsac-threshold", type=float, default=5.0)
    parser.add_argument("--magsac-confidence", type=float, default=0.999)
    parser.add_argument("--magsac-max-iters", type=int, default=10000)
    parser.add_argument("--vis-max-height", type=int, default=1150)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def read_rows_by_filename(path: Path) -> Dict[str, dict]:
    with path.open(newline="") as f:
        return {row["filename"]: row for row in csv.DictReader(f)}


def decode_dng_rgb(dng_path: Path, output_path: Path) -> str:
    try:
        with rawpy.imread(str(dng_path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8)
        Image.fromarray(rgb).save(output_path, quality=95)
        return "rawpy"
    except Exception as raw_error:
        preview_path = output_path
        with preview_path.open("wb") as f:
            result = subprocess.run(
                ["exiftool", "-b", "-PreviewImage", str(dng_path)],
                stdout=f,
                stderr=subprocess.PIPE,
                check=False,
            )
        if result.returncode != 0 or preview_path.stat().st_size == 0:
            raise RuntimeError(
                f"Failed to decode {dng_path} with rawpy ({raw_error}) and "
                f"failed to extract PreviewImage: {result.stderr.decode(errors='replace')}"
            )
        return "exiftool_preview"


def read_rgb(path: Path) -> np.ndarray:
    image = np.array(Image.open(path).convert("RGB"))
    return image


def read_geotiff_rgb_and_transform(path: Path) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    image = Image.open(path)
    rgb = np.array(image.convert("RGB"))
    scale = image.tag_v2.get(33550)
    tie = image.tag_v2.get(33922)
    if not scale or not tie:
        raise ValueError(f"{path} does not contain GeoTIFF pixel scale/tiepoint tags")
    scale_x = float(scale[0])
    scale_y = float(scale[1])
    origin_x = float(tie[3])
    origin_y = float(tie[4])
    return rgb, (origin_x, origin_y, scale_x, scale_y)


def lat_lon_to_web_mercator(lat: float, lon: float) -> Tuple[float, float]:
    x = WEB_MERCATOR_RADIUS_M * math.radians(lon)
    y = WEB_MERCATOR_RADIUS_M * math.log(
        math.tan(math.pi / 4.0 + math.radians(lat) / 2.0)
    )
    return x, y


def web_mercator_to_lat_lon(x: float, y: float) -> Tuple[float, float]:
    lon = math.degrees(x / WEB_MERCATOR_RADIUS_M)
    lat = math.degrees(2.0 * math.atan(math.exp(y / WEB_MERCATOR_RADIUS_M)) - math.pi / 2.0)
    return lat, lon


def pixel_to_web_mercator(
    pixel_xy: np.ndarray,
    transform: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    origin_x, origin_y, scale_x, scale_y = transform
    x = origin_x + float(pixel_xy[0]) * scale_x
    y = origin_y - float(pixel_xy[1]) * scale_y
    return x, y


def tensor_points(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float32)


def estimate_homography(
    pts0: np.ndarray,
    pts1: np.ndarray,
    threshold: float,
    confidence: float,
    max_iters: int,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    if len(pts0) < 4:
        return None, np.zeros((len(pts0),), dtype=bool)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    homography, mask = cv2.findHomography(
        pts0,
        pts1,
        method,
        ransacReprojThreshold=threshold,
        maxIters=max_iters,
        confidence=confidence,
    )
    if homography is None or mask is None:
        return None, np.zeros((len(pts0),), dtype=bool)
    return homography, mask.reshape(-1).astype(bool)


def project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    projected = cv2.perspectiveTransform(points.reshape(1, -1, 2).astype(np.float32), homography)
    return projected.reshape(-1, 2)


def scale_image_for_vis(image: np.ndarray, max_height: int) -> Tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, max_height / float(height))
    if scale == 1.0:
        return image.copy(), 1.0
    resized = cv2.resize(
        image,
        (round(width * scale), round(height * scale)),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def draw_label_panel(canvas: np.ndarray, lines: Iterable[str]) -> None:
    line_list = list(lines)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    line_height = 25
    pad = 12
    panel_h = pad * 2 + line_height * len(line_list)
    panel_w = min(canvas.shape[1] - 20, 1120)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.68, canvas, 0.32, 0, canvas)
    for i, line in enumerate(line_list):
        y = 10 + pad + 18 + i * line_height
        cv2.putText(canvas, line, (22, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def save_match_visualization(
    drone_rgb: np.ndarray,
    map_rgb: np.ndarray,
    pts0: np.ndarray,
    pts1: np.ndarray,
    inlier_mask: np.ndarray,
    homography: Optional[np.ndarray],
    gt_pixel: np.ndarray,
    pred_pixel: Optional[np.ndarray],
    lines: List[str],
    output_path: Path,
    max_height: int,
    seed: int,
) -> None:
    drone_vis, drone_scale = scale_image_for_vis(drone_rgb, max_height)
    map_vis, map_scale = scale_image_for_vis(map_rgb, max_height)
    gap = 24
    height = max(drone_vis.shape[0], map_vis.shape[0])
    width = drone_vis.shape[1] + gap + map_vis.shape[1]
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    canvas[: drone_vis.shape[0], : drone_vis.shape[1]] = drone_vis
    map_x0 = drone_vis.shape[1] + gap
    canvas[: map_vis.shape[0], map_x0 : map_x0 + map_vis.shape[1]] = map_vis

    rng = np.random.default_rng(seed)
    order = np.arange(len(pts0))
    rng.shuffle(order)
    draw0 = pts0.copy()
    draw1 = pts1.copy()
    draw0[:, 0] *= drone_scale
    draw0[:, 1] *= drone_scale
    draw1[:, 0] = draw1[:, 0] * map_scale + map_x0
    draw1[:, 1] *= map_scale
    for idx in order:
        color = (60, 60, 60)
        thickness = 1
        if idx < len(inlier_mask) and inlier_mask[idx]:
            color = (35, 220, 65)
            thickness = 2
        cv2.line(
            canvas,
            tuple(np.round(draw0[idx]).astype(int)),
            tuple(np.round(draw1[idx]).astype(int)),
            color,
            thickness,
            cv2.LINE_AA,
        )

    if homography is not None:
        h, w = drone_rgb.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        proj = project_points(homography, corners)
        proj[:, 0] = proj[:, 0] * map_scale + map_x0
        proj[:, 1] *= map_scale
        cv2.polylines(
            canvas,
            [np.round(proj).astype(np.int32)],
            isClosed=True,
            color=(255, 70, 35),
            thickness=3,
            lineType=cv2.LINE_AA,
        )

    gt_draw = (
        int(round(gt_pixel[0] * map_scale + map_x0)),
        int(round(gt_pixel[1] * map_scale)),
    )
    cv2.drawMarker(canvas, gt_draw, (0, 120, 255), cv2.MARKER_TILTED_CROSS, 28, 3, cv2.LINE_AA)
    cv2.circle(canvas, gt_draw, 13, (0, 120, 255), 2, cv2.LINE_AA)

    if pred_pixel is not None:
        pred_draw = (
            int(round(pred_pixel[0] * map_scale + map_x0)),
            int(round(pred_pixel[1] * map_scale)),
        )
        cv2.drawMarker(canvas, pred_draw, (255, 0, 0), cv2.MARKER_CROSS, 28, 3, cv2.LINE_AA)

    draw_label_panel(canvas, lines)
    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def save_meter_plot(
    dx: Optional[float],
    dy: Optional[float],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    ax.scatter([0], [0], c="#1f77b4", s=80, label="CSV GT")
    if dx is not None and dy is not None:
        ax.scatter([dx], [dy], c="#d62728", s=80, label="SP+LG predicted")
        ax.plot([0, dx], [0, dy], c="black", linewidth=1.5)
        margin = max(10.0, abs(dx), abs(dy)) * 1.25
    else:
        margin = 10.0
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_xlabel("East offset from CSV GT (m, EPSG:3857)")
    ax.set_ylabel("North offset from CSV GT (m, EPSG:3857)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dng_rgb_path = args.output_dir / f"{args.dng.stem}_rgb.jpg"
    dng_decode_method = decode_dng_rgb(args.dng, dng_rgb_path)
    drone_rgb = read_rgb(dng_rgb_path)
    map_rgb, transform = read_geotiff_rgb_and_transform(args.geotiff)

    rows = read_rows_by_filename(args.csv)
    row = rows[args.dng.name]
    gt_lat = float(row["lat"])
    gt_lon = float(row["lon"])
    gt_x, gt_y = lat_lon_to_web_mercator(gt_lat, gt_lon)
    origin_x, origin_y, scale_x, scale_y = transform
    gt_pixel = np.array([(gt_x - origin_x) / scale_x, (origin_y - gt_y) / scale_y], dtype=np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    extractor = SuperPoint(max_num_keypoints=args.max_num_keypoints).eval().to(device)
    matcher = LightGlue(features="superpoint").eval().to(device)

    image0 = numpy_image_to_torch(drone_rgb).to(device)
    image1 = numpy_image_to_torch(map_rgb).to(device)
    with torch.inference_mode():
        feats0 = extractor.extract(image0)
        feats1 = extractor.extract(image1)
        matches01 = matcher({"image0": feats0, "image1": feats1})
        feats0, feats1, matches01 = [rbd(x) for x in (feats0, feats1, matches01)]

    keypoints0 = tensor_points(feats0["keypoints"])
    keypoints1 = tensor_points(feats1["keypoints"])
    matches = matches01["matches"].detach().cpu().numpy()
    pts0 = keypoints0[matches[:, 0]] if len(matches) else np.empty((0, 2), np.float32)
    pts1 = keypoints1[matches[:, 1]] if len(matches) else np.empty((0, 2), np.float32)

    homography, inlier_mask = estimate_homography(
        pts0,
        pts1,
        args.magsac_threshold,
        args.magsac_confidence,
        args.magsac_max_iters,
    )
    pred_pixel = None
    pred_x = pred_y = pred_lat = pred_lon = None
    dx = dy = distance_m = ground_distance_m = None
    if homography is not None:
        h, w = drone_rgb.shape[:2]
        pred_pixel = project_points(
            homography,
            np.array([[w / 2.0, h / 2.0]], dtype=np.float32),
        )[0]
        pred_x, pred_y = pixel_to_web_mercator(pred_pixel, transform)
        pred_lat, pred_lon = web_mercator_to_lat_lon(pred_x, pred_y)
        dx = pred_x - gt_x
        dy = pred_y - gt_y
        distance_m = math.hypot(dx, dy)
        ground_distance_m = distance_m * math.cos(math.radians(gt_lat))

    inliers = int(inlier_mask.sum())
    inlier_ratio = inliers / len(matches) if len(matches) else 0.0
    lines = [
        f"pair: {args.dng.name} vs {args.geotiff.name}",
        f"DNG decode: {dng_decode_method} {drone_rgb.shape[1]}x{drone_rgb.shape[0]} | GeoTIFF: {map_rgb.shape[1]}x{map_rgb.shape[0]}",
        f"SP keypoints drone/map: {len(keypoints0)} / {len(keypoints1)}",
        f"LG matches: {len(matches)} | MAGSAC++ inliers: {inliers} ({inlier_ratio:.2%})",
        f"CSV GT lat/lon: {gt_lat:.8f}, {gt_lon:.8f} | GT marker: blue",
    ]
    if pred_lat is not None and pred_lon is not None:
        lines.append(f"Pred lat/lon: {pred_lat:.8f}, {pred_lon:.8f} | pred marker: red")
        lines.append(f"Offset dx/dy: {dx:.2f}, {dy:.2f} m | distance: {distance_m:.2f} m")
    else:
        lines.append("Homography failed: predicted coordinate unavailable")

    match_image_path = args.output_dir / f"{args.dng.stem}_sp_lg_matches.jpg"
    meter_plot_path = args.output_dir / f"{args.dng.stem}_meter_offset.png"
    save_match_visualization(
        drone_rgb,
        map_rgb,
        pts0,
        pts1,
        inlier_mask,
        homography,
        gt_pixel,
        pred_pixel,
        lines,
        match_image_path,
        args.vis_max_height,
        args.seed,
    )
    save_meter_plot(dx, dy, meter_plot_path)

    summary_path = args.output_dir / "summary.csv"
    fieldnames = [
        "dng_image",
        "geotiff_image",
        "dng_preview",
        "dng_decode_method",
        "sp_drone_keypoints",
        "sp_map_keypoints",
        "lg_matches",
        "magsac_inliers",
        "inlier_ratio",
        "gt_lat",
        "gt_lon",
        "gt_x_3857_m",
        "gt_y_3857_m",
        "gt_pixel_x",
        "gt_pixel_y",
        "pred_lat",
        "pred_lon",
        "pred_x_3857_m",
        "pred_y_3857_m",
        "pred_pixel_x",
        "pred_pixel_y",
        "dx_3857_m",
        "dy_3857_m",
        "distance_3857_m",
        "ground_distance_approx_m",
        "homography_ok",
        "match_image",
        "meter_plot",
    ]
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "dng_image": str(args.dng),
                "geotiff_image": str(args.geotiff),
                "dng_preview": str(dng_rgb_path),
                "dng_decode_method": dng_decode_method,
                "sp_drone_keypoints": len(keypoints0),
                "sp_map_keypoints": len(keypoints1),
                "lg_matches": len(matches),
                "magsac_inliers": inliers,
                "inlier_ratio": f"{inlier_ratio:.6f}",
                "gt_lat": f"{gt_lat:.10f}",
                "gt_lon": f"{gt_lon:.10f}",
                "gt_x_3857_m": f"{gt_x:.4f}",
                "gt_y_3857_m": f"{gt_y:.4f}",
                "gt_pixel_x": f"{gt_pixel[0]:.3f}",
                "gt_pixel_y": f"{gt_pixel[1]:.3f}",
                "pred_lat": "" if pred_lat is None else f"{pred_lat:.10f}",
                "pred_lon": "" if pred_lon is None else f"{pred_lon:.10f}",
                "pred_x_3857_m": "" if pred_x is None else f"{pred_x:.4f}",
                "pred_y_3857_m": "" if pred_y is None else f"{pred_y:.4f}",
                "pred_pixel_x": "" if pred_pixel is None else f"{pred_pixel[0]:.3f}",
                "pred_pixel_y": "" if pred_pixel is None else f"{pred_pixel[1]:.3f}",
                "dx_3857_m": "" if dx is None else f"{dx:.4f}",
                "dy_3857_m": "" if dy is None else f"{dy:.4f}",
                "distance_3857_m": "" if distance_m is None else f"{distance_m:.4f}",
                "ground_distance_approx_m": ""
                if ground_distance_m is None
                else f"{ground_distance_m:.4f}",
                "homography_ok": str(homography is not None),
                "match_image": str(match_image_path),
                "meter_plot": str(meter_plot_path),
            }
        )
    print(f"Wrote {match_image_path}")
    print(f"Wrote {meter_plot_path}")
    print(f"Wrote {summary_path}")
    if distance_m is not None:
        print(
            f"matches={len(matches)} inliers={inliers} "
            f"dx={dx:.3f} dy={dy:.3f} distance_3857_m={distance_m:.3f}"
        )
    else:
        print(f"matches={len(matches)} inliers={inliers} homography failed")


if __name__ == "__main__":
    main()
