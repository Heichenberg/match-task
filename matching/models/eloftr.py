from __future__ import annotations

import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from ..base import MatcherBase, MatchResult
from ..registry import register_model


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


@register_model("eloftr")
class EfficientLoFTRMatcher(MatcherBase):
    name = "eloftr"

    def __init__(self) -> None:
        self.config: Dict[str, Any] = {}
        self.weights: Optional[str] = None
        self.model = None
        self.device = None

    def load(self, config: Dict[str, Any], weights: Optional[str] = None) -> None:
        self.config = dict(config)
        self.weights = weights
        source_root = Path(__file__).resolve().parents[2] / "models" / "EfficientLoFTR"
        sys.path.insert(0, str(source_root))
        sys.path.insert(0, str(source_root / "src"))

        try:
            import torch
            from src.loftr import LoFTR, full_default_cfg, reparameter
        except ImportError as exc:
            raise ImportError(
                "Unable to import EfficientLoFTR from models/EfficientLoFTR. "
                "Make sure the repository dependencies are installed and the package path is available."
            ) from exc

        device = self.config.get("device", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("EfficientLoFTR config requested CUDA, but CUDA is not available.")
        self.device = torch.device(device)

        weight_path = self.weights or self.config.get("weights")
        if weight_path is None:
            weight_path = source_root / "weights" / "eloftr_outdoor.ckpt"
        weight_path = Path(weight_path).expanduser()
        if not weight_path.is_absolute():
            weight_path = Path(__file__).resolve().parents[2] / weight_path
        if not weight_path.exists():
            raise FileNotFoundError(f"EfficientLoFTR weights not found: {weight_path}")

        try:
            self.model = LoFTR(config=deepcopy(full_default_cfg))
            checkpoint = torch.load(str(weight_path), map_location=self.device)
            state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
            self.model.load_state_dict(state_dict)
            self.model = reparameter(self.model)
            self.model = self.model.eval().to(self.device)
            self.weights = str(weight_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load EfficientLoFTR weights: {exc}") from exc

    def prepare_input(self, drone_image: Any, satellite_image: Any, meta: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "drone_image": _as_gray_uint8(drone_image),
            "satellite_image": _as_gray_uint8(satellite_image),
            "meta": meta,
        }

    def match(self, prepared_input: Dict[str, Any]) -> MatchResult:
        if self.model is None:
            raise RuntimeError("EfficientLoFTR model is not loaded.")

        import torch

        max_long_edge = self.config.get("max_long_edge")
        drone_resized, drone_info = _resize_to_multiple_of_32(
            prepared_input["drone_image"], max_long_edge
        )
        sat_resized, sat_info = _resize_to_multiple_of_32(
            prepared_input["satellite_image"], max_long_edge
        )
        batch = {
            "image0": _image_to_tensor(drone_resized, self.device),
            "image1": _image_to_tensor(sat_resized, self.device),
        }
        with torch.no_grad():
            self.model(batch)

        mkpts0 = batch["mkpts0_f"].detach().cpu().numpy().astype(np.float32)
        mkpts1 = batch["mkpts1_f"].detach().cpu().numpy().astype(np.float32)
        scores = batch["mconf"].detach().cpu().numpy().astype(np.float32)
        keypoints0 = _points_to_original(mkpts0, drone_info)
        keypoints1 = _points_to_original(mkpts1, sat_info)
        matches = np.column_stack(
            [
                np.arange(len(keypoints0), dtype=np.int64),
                np.arange(len(keypoints1), dtype=np.int64),
            ]
        )

        return MatchResult(
            keypoints_drone=keypoints0,
            keypoints_satellite=keypoints1,
            matches=matches,
            scores=scores,
            transform=None,
            metadata={
                "device": str(self.device),
                "weights": self.weights,
                "num_matches": int(len(matches)),
                "max_long_edge": max_long_edge,
                "drone_resize": {
                    "original": [drone_info.original_width, drone_info.original_height],
                    "resized": [drone_info.resized_width, drone_info.resized_height],
                },
                "satellite_resize": {
                    "original": [sat_info.original_width, sat_info.original_height],
                    "resized": [sat_info.resized_width, sat_info.resized_height],
                },
            },
        )


def _as_gray_uint8(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        if array.size and array.max() <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return array
    return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)


def _resize_to_multiple_of_32(
    image: np.ndarray,
    max_long_edge: Optional[int] = None,
) -> tuple[np.ndarray, ResizeInfo]:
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


def _image_to_tensor(image: np.ndarray, device: Any) -> Any:
    import torch

    return torch.from_numpy(image)[None][None].float().to(device) / 255.0


def _points_to_original(points: np.ndarray, info: ResizeInfo) -> np.ndarray:
    result = points.astype(np.float32).copy()
    if len(result):
        result[:, 0] *= info.scale_x_to_original
        result[:, 1] *= info.scale_y_to_original
    return result
