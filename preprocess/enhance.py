from __future__ import annotations

import cv2
import numpy as np


def apply_clahe(gray_image: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray_image)


def enhance_point_line(gray_image: np.ndarray) -> np.ndarray:
    clahe_image = apply_clahe(gray_image)
    edges = cv2.Canny(clahe_image, 50, 150)
    enhanced = cv2.addWeighted(clahe_image, 0.75, edges, 0.25, 0)
    return enhanced


def rotate_by_yaw(image: np.ndarray, yaw_degrees: float) -> np.ndarray:
    import numpy as np
    from .image import rotate_image_keep_size

    if np.isnan(yaw_degrees) or np.isinf(yaw_degrees):
        return image
    return rotate_image_keep_size(image, -yaw_degrees)
