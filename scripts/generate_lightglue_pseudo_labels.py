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

LIGHTGLUE_ROOT = REPO_ROOT / "models" / "LightGlue"
if str(LIGHTGLUE_ROOT) not in sys.path:
    sys.path.insert(0, str(LIGHTGLUE_ROOT))

from preprocess import load_rgb
from preprocess.pipeline import build_default_pipeline
from utils.file import ensure_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SuperPoint pseudo matches from landmark homographies.")
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset/12"))
    parser.add_argument("--landmark-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lightglue_pseudo_labels"))
    parser.add_argument("--max-long-edge", type=int, default=1200)
    parser.add_argument("--yaw-field", default="Phi1")
    parser.add_argument("--max-num-keypoints", type=int, default=1024)
    parser.add_argument("--radius-px", type=float, default=8.0)
    parser.add_argument("--descriptor-threshold", type=float, default=0.55)
    parser.add_argument("--magsac-threshold", type=float, default=5.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from lightglue import SuperPoint
    from lightglue.utils import numpy_image_to_torch, rbd

    device = resolve_device(args.device, torch)
    output_dir = ensure_directory(args.output_dir)
    label_dir = ensure_directory(output_dir / "labels")
    vis_dir = ensure_directory(output_dir / "visualization")
    landmark_dir = args.landmark_dir or args.dataset_root / "landmarks_bigwrap"

    drone_rows = read_csv_by_key(next(path for path in args.dataset_root.glob("*.csv") if not path.name.endswith("_satellite.csv")), "filename")
    extractor = SuperPoint(max_num_keypoints=args.max_num_keypoints).eval().to(device)
    pipeline = build_default_pipeline(
        max_long_edge=args.max_long_edge,
        rotate_uav_by_yaw=True,
        yaw_field=args.yaw_field,
        enhance_point_line_flag=False,
    )
    sat_pipeline = build_default_pipeline(
        max_long_edge=args.max_long_edge,
        rotate_uav_by_yaw=False,
        enhance_point_line_flag=False,
    )

    summary_rows = []
    for landmark_path in sorted(landmark_dir.glob("*landmarks.csv")):
        raw_stem = landmark_path.name.replace("landmarks.csv", "")
        stem = raw_stem.replace("-", "_")
        image_name = f"{stem}.jpg"
        drone_path = args.dataset_root / "drone" / image_name
        sat_path = args.dataset_root / "satellite" / image_name
        if not drone_path.exists() or not sat_path.exists():
            continue

        drone_raw = load_rgb(drone_path)
        sat_raw = load_rgb(sat_path)
        drone_meta = drone_rows.get(image_name, {})
        drone_img, drone_meta_processed = pipeline(drone_raw, drone_meta)
        sat_img, sat_meta_processed = sat_pipeline(sat_raw, {})
        drone_u8 = to_uint8(drone_img)
        sat_u8 = to_uint8(sat_img)

        landmarks_raw = read_landmarks(landmark_path, drone_raw.shape, sat_raw.shape)
        landmarks_uav = transform_points_for_preprocess(
            np.asarray([[p[0], p[1]] for p in landmarks_raw], dtype=np.float32),
            drone_raw.shape,
            args.max_long_edge,
            yaw_degrees=float(drone_meta.get(args.yaw_field, 0.0)),
        )
        landmarks_sat = transform_points_for_preprocess(
            np.asarray([[p[2], p[3]] for p in landmarks_raw], dtype=np.float32),
            sat_raw.shape,
            args.max_long_edge,
            yaw_degrees=None,
        )
        homography, landmark_inliers = estimate_homography(landmarks_uav, landmarks_sat, args.magsac_threshold)

        if homography is None:
            summary_rows.append(make_summary(stem, len(landmarks_raw), 0, 0, 0, 0, "homography_failed"))
            continue

        with torch.inference_mode():
            feats0 = rbd(extractor.extract(numpy_image_to_torch(drone_u8).to(device)))
            feats1 = rbd(extractor.extract(numpy_image_to_torch(sat_u8).to(device)))
        kpts0 = feats0["keypoints"].detach().cpu().numpy().astype(np.float32)
        kpts1 = feats1["keypoints"].detach().cpu().numpy().astype(np.float32)
        desc0 = feats0["descriptors"].detach().cpu().numpy().astype(np.float32)
        desc1 = feats1["descriptors"].detach().cpu().numpy().astype(np.float32)

        matches, geom_dist, desc_sim = build_pseudo_matches(
            kpts0,
            kpts1,
            desc0,
            desc1,
            homography,
            args.radius_px,
            args.descriptor_threshold,
        )
        np.savez_compressed(
            label_dir / f"{stem}.npz",
            image_name=image_name,
            keypoints0=kpts0,
            keypoints1=kpts1,
            descriptors0=desc0,
            descriptors1=desc1,
            image_size0=np.asarray([drone_u8.shape[1], drone_u8.shape[0]], dtype=np.float32),
            image_size1=np.asarray([sat_u8.shape[1], sat_u8.shape[0]], dtype=np.float32),
            matches=matches,
            geom_dist=geom_dist,
            desc_sim=desc_sim,
        )
        draw_visualization(vis_dir / f"{stem}_pseudo.jpg", drone_u8, sat_u8, kpts0, kpts1, matches, geom_dist)
        summary_rows.append(
            make_summary(
                stem,
                len(landmarks_raw),
                int(landmark_inliers.sum()),
                len(kpts0),
                len(kpts1),
                len(matches),
                "",
                float(np.median(geom_dist)) if len(geom_dist) else None,
                float(np.mean(desc_sim)) if len(desc_sim) else None,
            )
        )

    write_summary(output_dir / "summary.csv", summary_rows)
    print(f"Wrote {output_dir / 'summary.csv'}")
    print(f"Wrote pseudo labels to {label_dir}")
    print(f"Wrote visualizations to {vis_dir}")


def resolve_device(device_arg: str, torch_module: object):
    if device_arg == "cuda":
        if not torch_module.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch_module.device("cuda")
    if device_arg == "cpu":
        return torch_module.device("cpu")
    return torch_module.device("cuda" if torch_module.cuda.is_available() else "cpu")


def read_csv_by_key(path: Path, key: str) -> Dict[str, Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row[key]: row for row in csv.DictReader(handle)}


def read_landmarks(path: Path, drone_shape: Tuple[int, ...], sat_shape: Tuple[int, ...]) -> List[Tuple[float, float, float, float]]:
    drone_h, drone_w = drone_shape[:2]
    sat_h, sat_w = sat_shape[:2]
    points = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 6 or row[1].strip().lower() != "true":
                continue
            uav_x, uav_y = float(row[2]), float(row[3])
            sat_x, sat_y = float(row[4]), float(row[5])
            if 0 <= uav_x < drone_w and 0 <= uav_y < drone_h and 0 <= sat_x < sat_w and 0 <= sat_y < sat_h:
                points.append((uav_x, uav_y, sat_x, sat_y))
    return points


def transform_points_for_preprocess(
    points: np.ndarray,
    image_shape: Tuple[int, ...],
    max_long_edge: int | None,
    yaw_degrees: float | None,
) -> np.ndarray:
    if len(points) == 0:
        return points
    height, width = image_shape[:2]
    scale = 1.0
    if max_long_edge is not None and max(height, width) > max_long_edge:
        scale = max_long_edge / float(max(height, width))
    result = points.astype(np.float32).copy() * scale
    new_width = int(round(width * scale))
    new_height = int(round(height * scale))
    if yaw_degrees is not None and math.isfinite(yaw_degrees):
        matrix = cv2.getRotationMatrix2D(((new_width - 1) / 2.0, (new_height - 1) / 2.0), -yaw_degrees, 1.0)
        ones = np.ones((len(result), 1), dtype=np.float32)
        result = np.hstack([result, ones]) @ matrix.T
    return result.astype(np.float32)


def estimate_homography(pts0: np.ndarray, pts1: np.ndarray, threshold: float) -> Tuple[np.ndarray | None, np.ndarray]:
    if len(pts0) < 4:
        return None, np.zeros((len(pts0),), dtype=bool)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    homography, mask = cv2.findHomography(pts0, pts1, method, ransacReprojThreshold=threshold, maxIters=10000, confidence=0.999)
    if homography is None or mask is None:
        return None, np.zeros((len(pts0),), dtype=bool)
    return homography, mask.reshape(-1).astype(bool)


def build_pseudo_matches(
    kpts0: np.ndarray,
    kpts1: np.ndarray,
    desc0: np.ndarray,
    desc1: np.ndarray,
    homography: np.ndarray,
    radius_px: float,
    descriptor_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(kpts0) == 0 or len(kpts1) == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
    projected01 = project_points(homography, kpts0)
    inv_h = np.linalg.inv(homography)
    projected10 = project_points(inv_h, kpts1)
    d01 = pairwise_l2(projected01, kpts1)
    d10 = pairwise_l2(projected10, kpts0)
    nn01 = d01.argmin(axis=1)
    dist01 = d01[np.arange(len(kpts0)), nn01]
    nn10 = d10.argmin(axis=1)
    desc_sim_all = desc0 @ desc1.T

    matches = []
    geom_dist = []
    desc_sim = []
    used1 = set()
    for idx0, idx1 in enumerate(nn01):
        if nn10[idx1] != idx0:
            continue
        if dist01[idx0] > radius_px:
            continue
        sim = float(desc_sim_all[idx0, idx1])
        if sim < descriptor_threshold:
            continue
        if int(idx1) in used1:
            continue
        used1.add(int(idx1))
        matches.append((idx0, int(idx1)))
        geom_dist.append(float(dist01[idx0]))
        desc_sim.append(sim)
    return (
        np.asarray(matches, dtype=np.int64),
        np.asarray(geom_dist, dtype=np.float32),
        np.asarray(desc_sim, dtype=np.float32),
    )


def pairwise_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    projected = cv2.perspectiveTransform(points.reshape(1, -1, 2).astype(np.float32), homography)
    return projected.reshape(-1, 2)


def to_uint8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array * 255.0 if array.size and array.max() <= 1.0 else array, 0, 255).astype(np.uint8)
    return array


def draw_visualization(
    output_path: Path,
    drone: np.ndarray,
    sat: np.ndarray,
    kpts0: np.ndarray,
    kpts1: np.ndarray,
    matches: np.ndarray,
    geom_dist: np.ndarray,
) -> None:
    left = cv2.cvtColor(drone, cv2.COLOR_RGB2BGR) if drone.ndim == 3 else cv2.cvtColor(drone, cv2.COLOR_GRAY2BGR)
    right = cv2.cvtColor(sat, cv2.COLOR_RGB2BGR) if sat.ndim == 3 else cv2.cvtColor(sat, cv2.COLOR_GRAY2BGR)
    height = max(left.shape[0], right.shape[0])
    canvas = np.zeros((height, left.shape[1] + right.shape[1], 3), dtype=np.uint8)
    canvas[: left.shape[0], : left.shape[1]] = left
    canvas[: right.shape[0], left.shape[1] :] = right
    offset = left.shape[1]
    for draw_idx, (idx0, idx1) in enumerate(matches[:300]):
        p0 = tuple(np.round(kpts0[idx0]).astype(int))
        p1_raw = np.round(kpts1[idx1]).astype(int)
        p1 = (int(p1_raw[0] + offset), int(p1_raw[1]))
        color = (0, int(max(80, 255 - min(geom_dist[draw_idx], 8.0) / 8.0 * 120)), 255)
        cv2.circle(canvas, p0, 2, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 2, color, -1, cv2.LINE_AA)
        cv2.line(canvas, p0, p1, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"pseudo matches={len(matches)}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, f"pseudo matches={len(matches)}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(output_path), canvas)


def make_summary(
    pair: str,
    landmark_points: int,
    landmark_inliers: int,
    keypoints0: int,
    keypoints1: int,
    pseudo_matches: int,
    note: str,
    median_geom_dist: float | None = None,
    mean_desc_sim: float | None = None,
) -> Dict[str, str | int]:
    return {
        "pair": pair,
        "landmark_points": landmark_points,
        "landmark_inliers": landmark_inliers,
        "keypoints_uav": keypoints0,
        "keypoints_satellite": keypoints1,
        "pseudo_matches": pseudo_matches,
        "median_geom_dist_px": "" if median_geom_dist is None else f"{median_geom_dist:.3f}",
        "mean_desc_sim": "" if mean_desc_sim is None else f"{mean_desc_sim:.4f}",
        "note": note,
    }


def write_summary(path: Path, rows: List[Dict[str, str | int]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
