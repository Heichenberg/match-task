from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..base import MatcherBase, MatchResult
from ..registry import register_model


@register_model("lightglue")
class LightGlueMatcher(MatcherBase):
    name = "lightglue"

    def __init__(self) -> None:
        self.config: Dict[str, Any] = {}
        self.weights: Optional[str] = None
        self.extractor = None
        self.matcher = None
        self.device = None
        self.rbd = None
        self.numpy_image_to_torch = None

    def load(self, config: Dict[str, Any], weights: Optional[str] = None) -> None:
        self.config = dict(config)
        self.weights = weights
        source_root = Path(__file__).resolve().parents[2] / "models" / "LightGlue"
        sys.path.insert(0, str(source_root))

        try:
            import torch
            from lightglue import LightGlue, SuperPoint
            from lightglue.utils import numpy_image_to_torch, rbd
        except ImportError as exc:
            raise ImportError(
                "Unable to import LightGlue from models/LightGlue. "
                "Install the LightGlue repository dependencies or add it to PYTHONPATH."
            ) from exc

        device = self.config.get("device", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("LightGlue config requested CUDA, but CUDA is not available.")

        self.device = torch.device(device)
        self.numpy_image_to_torch = numpy_image_to_torch
        self.rbd = rbd
        self.extractor = (
            SuperPoint(max_num_keypoints=self.config.get("max_num_keypoints", 2048))
            .eval()
            .to(self.device)
        )
        matcher_options = dict(self.config.get("matcher_options", {}))
        self.matcher = (
            LightGlue(features=self.config.get("features", "superpoint"), **matcher_options)
            .eval()
            .to(self.device)
        )
        if self.weights:
            import torch

            weight_path = Path(self.weights).expanduser()
            if not weight_path.is_absolute():
                weight_path = Path(__file__).resolve().parents[2] / weight_path
            checkpoint = torch.load(str(weight_path), map_location=self.device)
            state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
            self.matcher.load_state_dict(state_dict, strict=False)

    def prepare_input(self, drone_image: Any, satellite_image: Any, meta: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "drone_image": _as_uint8_image(drone_image),
            "satellite_image": _as_uint8_image(satellite_image),
            "meta": meta,
        }

    def match(self, prepared_input: Dict[str, Any]) -> MatchResult:
        if self.matcher is None or self.extractor is None:
            raise RuntimeError("LightGlue matcher is not loaded.")

        import torch

        image0 = self.numpy_image_to_torch(prepared_input["drone_image"]).to(self.device)
        image1 = self.numpy_image_to_torch(prepared_input["satellite_image"]).to(self.device)

        with torch.inference_mode():
            feats0 = self.extractor.extract(image0)
            feats1 = self.extractor.extract(image1)
            matches01 = self.matcher({"image0": feats0, "image1": feats1})
            feats0, feats1, matches01 = [self.rbd(x) for x in (feats0, feats1, matches01)]

        keypoints0 = feats0["keypoints"].detach().cpu().numpy().astype(np.float32)
        keypoints1 = feats1["keypoints"].detach().cpu().numpy().astype(np.float32)
        matches = matches01["matches"].detach().cpu().numpy().astype(np.int64)
        scores = matches01.get("scores")
        if scores is None:
            scores_np = np.ones((len(matches),), dtype=np.float32)
        else:
            scores_np = scores.detach().cpu().numpy().astype(np.float32)

        return MatchResult(
            keypoints_drone=keypoints0,
            keypoints_satellite=keypoints1,
            matches=matches,
            scores=scores_np,
            transform=None,
            metadata={
                "device": str(self.device),
                "features": self.config.get("features", "superpoint"),
                "max_num_keypoints": self.config.get("max_num_keypoints", 2048),
                "num_keypoints_drone": int(len(keypoints0)),
                "num_keypoints_satellite": int(len(keypoints1)),
                "num_matches": int(len(matches)),
            },
        )


def _as_uint8_image(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype == np.uint8:
        return array
    if array.size and array.max() <= 1.0:
        array = array * 255.0
    return np.clip(array, 0, 255).astype(np.uint8)
