from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import cv2
import numpy as np

from .enhance import enhance_point_line, rotate_by_yaw
from .image import normalize_image, resize_keep_aspect

PipelineStep = Callable[[np.ndarray, Dict[str, Any]], Tuple[np.ndarray, Dict[str, Any]]]


class PreprocessPipeline:
    def __init__(self, steps: List[PipelineStep]):
        self.steps = steps

    def __call__(self, image: np.ndarray, meta: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        for step in self.steps:
            image, meta = step(image, meta)
        return image, meta


def build_default_pipeline(
    max_long_edge: int | None = None,
    rotate_uav_by_yaw: bool = False,
    enhance_point_line_flag: bool = False,
    yaw_field: str | None = None,
) -> PreprocessPipeline:
    steps: List[PipelineStep] = []

    def resize_step(image: np.ndarray, meta: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        meta = dict(meta)
        meta.setdefault("original_shape", tuple(image.shape[:2]))
        if max_long_edge is None:
            meta["processed_shape"] = tuple(image.shape[:2])
            return image, meta
        resized, scale = resize_keep_aspect(image, max_long_edge)
        meta["resize_scale"] = scale
        meta["processed_shape"] = tuple(resized.shape[:2])
        return resized, meta

    def normalize_step(image: np.ndarray, meta: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        return normalize_image(image), meta

    def yaw_step(image: np.ndarray, meta: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        candidate_fields = [yaw_field] if yaw_field else ["yaw", "Phi1", "Phi2"]
        field = next((name for name in candidate_fields if name and name in meta), None)
        if rotate_uav_by_yaw and field is not None:
            meta = dict(meta)
            meta["yaw_field"] = field
            meta["yaw_rotation_applied_degrees"] = -float(meta[field])
            return rotate_by_yaw(image, float(meta[field])), meta
        return image, meta

    def enhancement_step(image: np.ndarray, meta: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        if enhance_point_line_flag:
            meta = dict(meta)
            meta["enhance_point_line"] = True
            if image.ndim == 3:
                work = image
                if work.dtype != np.uint8:
                    work = np.clip(work * 255.0 if work.max() <= 1.0 else work, 0, 255).astype(np.uint8)
                gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
                if gray.dtype != np.uint8:
                    gray = np.clip(gray * 255.0 if gray.max() <= 1.0 else gray, 0, 255).astype(np.uint8)
            return enhance_point_line(gray), meta
        return image, meta

    steps.append(resize_step)
    steps.append(normalize_step)
    steps.append(yaw_step)
    steps.append(enhancement_step)
    return PreprocessPipeline(steps)
