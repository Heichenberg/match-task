from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class MatchResult:
    keypoints_drone: Any
    keypoints_satellite: Any
    matches: Any
    scores: Any
    transform: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None


class MatcherBase(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def load(self, config: Dict[str, Any], weights: Optional[str] = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def prepare_input(
        self, drone_image: Any, satellite_image: Any, meta: Dict[str, Any]
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def match(self, prepared_input: Any) -> MatchResult:
        raise NotImplementedError
