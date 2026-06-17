from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from ..base import MatcherBase, MatchResult
from ..registry import register_model


@register_model("dummy")
class DummyMatcher(MatcherBase):
    name = "dummy"

    def __init__(self) -> None:
        self.config = {}

    def load(self, config: Dict[str, Any], weights: Optional[str] = None) -> None:
        self.config = dict(config)

    def prepare_input(self, drone_image: Any, satellite_image: Any, meta: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "drone_image": drone_image,
            "satellite_image": satellite_image,
            "meta": meta,
        }

    def match(self, prepared_input: Dict[str, Any]) -> MatchResult:
        drone = prepared_input["drone_image"]
        satellite = prepared_input["satellite_image"]

        empty_matches = np.zeros((0, 2), dtype=np.int64)
        return MatchResult(
            keypoints_drone=np.zeros((0, 2), dtype=np.float32),
            keypoints_satellite=np.zeros((0, 2), dtype=np.float32),
            matches=empty_matches,
            scores=np.zeros((0,), dtype=np.float32),
            transform=None,
            metadata={"note": "dummy matcher returned no matches"},
        )
