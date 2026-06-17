from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

from utils.geo import haversine_distance

ImagePath = Union[str, Path]


@dataclass
class ImagePair:
    drone_image_path: Path
    satellite_image_path: Path
    drone_meta: Dict[str, str]
    satellite_meta: Dict[str, str]


class DatasetLoader:
    def __init__(
        self,
        root: ImagePath,
        match_strategy: str = "one_to_one_by_order",
        max_pairs: Optional[int] = None,
    ):
        self.root = Path(root).expanduser().resolve()
        self.match_strategy = match_strategy
        self.max_pairs = max_pairs
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")
        self.dataset = self._build_dataset()

    def _build_dataset(self) -> "UAVVisLocDataset":
        if (self.root / "drone").exists() and (self.root / "satellite").exists():
            return UAVVisLocDataset(
                self.root,
                match_strategy=self.match_strategy,
                max_pairs=self.max_pairs,
            )
        raise ValueError(
            "Unsupported dataset layout. Expected a root folder containing 'drone' and 'satellite' subfolders."
        )

    def __iter__(self) -> Iterator[ImagePair]:
        yield from self.dataset


class UAVVisLocDataset:
    IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    MATCH_STRATEGIES = {
        "auto",
        "one_to_one",
        "one_to_one_by_order",
        "one_to_one_by_name",
        "nearest_by_gps",
    }

    def __init__(
        self,
        root: Path,
        match_strategy: str = "one_to_one_by_order",
        max_pairs: Optional[int] = None,
    ):
        self.root = root
        self.match_strategy = match_strategy
        if self.match_strategy not in self.MATCH_STRATEGIES:
            raise ValueError(
                f"Unsupported match_strategy '{self.match_strategy}'. "
                f"Available strategies: {sorted(self.MATCH_STRATEGIES)}"
            )
        self.drone_dir = self.root / "drone"
        self.satellite_dir = self.root / "satellite"
        self.drone_csv = self._find_csv(self.root, suffix=".csv", exclude_suffix="_satellite.csv")
        self.satellite_csv = self._find_csv(self.root, suffix="_satellite.csv")
        self.drone_rows = self._read_csv(self.drone_csv) if self.drone_csv else {}
        self.satellite_rows = self._read_csv(self.satellite_csv) if self.satellite_csv else {}
        self.pairs = self._resolve_pairs()
        if max_pairs is not None:
            self.pairs = self.pairs[:max_pairs]

    def _find_csv(self, root: Path, suffix: str, exclude_suffix: Optional[str] = None) -> Optional[Path]:
        candidates = [path for path in root.glob(f"*{suffix}") if path.is_file()]
        if exclude_suffix:
            candidates = [p for p in candidates if not p.name.endswith(exclude_suffix)]
        return candidates[0] if candidates else None

    def _read_csv(self, path: Path) -> Dict[str, Dict[str, str]]:
        if path is None:
            return {}
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            return {
                row.get(
                    "image",
                    row.get("filename", row.get("mapname", row.get("name", path.stem))),
                ): row
                for row in reader
            }

    def _sorted_images(self, folder: Path) -> List[Path]:
        images = [path for path in folder.iterdir() if path.suffix.lower() in self.IMAGE_SUFFIXES]
        return sorted(images, key=lambda path: path.name)

    def _resolve_pairs(self) -> List[Tuple[Path, Path]]:
        drone_images = self._sorted_images(self.drone_dir)
        satellite_images = self._sorted_images(self.satellite_dir)

        if not drone_images or not satellite_images:
            raise ValueError("Drone or satellite folders do not contain any supported image files.")

        if self.match_strategy in {"one_to_one", "one_to_one_by_order"}:
            return self._pair_by_order(drone_images, satellite_images)

        if self.match_strategy == "one_to_one_by_name":
            return self._pair_by_name(drone_images, satellite_images)

        if self.match_strategy == "nearest_by_gps":
            return self._pair_by_nearest_gps(drone_images)

        if self.match_strategy == "auto":
            try:
                return self._pair_by_name(drone_images, satellite_images)
            except ValueError:
                return self._pair_by_order(drone_images, satellite_images)

        raise ValueError(
            "Cannot determine 1:1 pairs automatically. Please ensure drone and satellite folders "
            "have matching names or the same number of images."
        )

    def _pair_by_order(self, drone_images: List[Path], satellite_images: List[Path]) -> List[Tuple[Path, Path]]:
        if len(drone_images) != len(satellite_images):
            raise ValueError(
                "one_to_one_by_order requires drone and satellite folders to contain the same number of images. "
                f"Got {len(drone_images)} drone images and {len(satellite_images)} satellite images."
            )
        return list(zip(drone_images, satellite_images))

    def _pair_by_name(self, drone_images: List[Path], satellite_images: List[Path]) -> List[Tuple[Path, Path]]:
        drone_by_name = {path.name: path for path in drone_images}
        satellite_by_name = {path.name: path for path in satellite_images}
        names = sorted(set(drone_by_name) & set(satellite_by_name))
        if not names:
            raise ValueError("one_to_one_by_name requires at least one shared filename.")
        return [(drone_by_name[name], satellite_by_name[name]) for name in names]

    def _pair_by_nearest_gps(self, drone_images: List[Path]) -> List[Tuple[Path, Path]]:
        if not self.drone_rows:
            raise ValueError("nearest_by_gps requires drone metadata with latitude/longitude columns.")
        if not self.satellite_rows:
            raise ValueError("nearest_by_gps requires satellite metadata with latitude/longitude columns.")

        pairs = []
        for drone_path in drone_images:
            meta = self.drone_rows.get(drone_path.name, {})
            latitude = self._meta_float(meta, "latitude", "lat")
            longitude = self._meta_float(meta, "longitude", "lon", "lng")
            if latitude is None or longitude is None:
                raise ValueError(f"Drone metadata for {drone_path.name} lacks latitude/longitude.")
            pairs.append((drone_path, self.find_closest_satellite(latitude, longitude)))
        return pairs

    def _meta_float(self, meta: Dict[str, str], *keys: str) -> Optional[float]:
        for key in keys:
            value = meta.get(key)
            if value not in (None, ""):
                return float(value)
        return None

    def __iter__(self) -> Iterator[ImagePair]:
        for drone_path, satellite_path in self.pairs:
            drone_meta = self.drone_rows.get(drone_path.name, {})
            satellite_meta = self.satellite_rows.get(satellite_path.name, {})
            yield ImagePair(
                drone_image_path=drone_path,
                satellite_image_path=satellite_path,
                drone_meta=drone_meta,
                satellite_meta=satellite_meta,
            )

    def find_closest_satellite(self, latitude: float, longitude: float) -> Path:
        best = None
        best_dist = float("inf")
        for path, meta in self.satellite_rows.items():
            lat = self._meta_float(meta, "latitude", "lat")
            lon = self._meta_float(meta, "longitude", "lon", "lng")
            if lat is None or lon is None:
                continue
            dist = haversine_distance(latitude, longitude, lat, lon)
            if dist < best_dist:
                best_dist = dist
                best = self.satellite_dir / path
        if best is None:
            raise ValueError("Satellite metadata is empty or invalid.")
        return best
