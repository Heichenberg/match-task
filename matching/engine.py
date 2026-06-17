from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from preprocess import load_rgb
from preprocess.pipeline import build_default_pipeline
from .dataset import DatasetLoader
from .output import MatchOutputWriter
from .registry import create_matcher


def run_matching(
    dataset_root: str,
    model_name: str,
    model_config: Dict[str, Any],
    weights: Optional[str] = None,
    output_dir: Optional[str] = None,
    preprocessing: Optional[Dict[str, Any]] = None,
    dataset_config: Optional[Dict[str, Any]] = None,
    output_config: Optional[Dict[str, Any]] = None,
) -> Path:
    dataset_config = dataset_config or {}
    output_config = output_config or {}
    dataset = DatasetLoader(
        dataset_root,
        match_strategy=dataset_config.get("match_strategy", "one_to_one_by_order"),
        max_pairs=dataset_config.get("max_pairs"),
    )
    matcher = create_matcher(model_name, model_config, weights)
    pipeline = build_default_pipeline(
        max_long_edge=preprocessing.get("max_long_edge") if preprocessing else None,
        rotate_uav_by_yaw=preprocessing.get("rotate_uav_by_yaw", False) if preprocessing else False,
        enhance_point_line_flag=preprocessing.get("enhance_point_line", False) if preprocessing else False,
        yaw_field=preprocessing.get("yaw_field") if preprocessing else None,
    )

    output_path = Path(output_dir) if output_dir else Path(dataset_root) / "matching_output"
    writer = MatchOutputWriter(
        output_path,
        save_json=output_config.get("save_json", True),
        save_visualization=output_config.get("save_visualization", False),
        visualization_dir=output_config.get("visualization_dir"),
        evaluate_geolocation=output_config.get("evaluate_geolocation", False),
        magsac_threshold=output_config.get("magsac_threshold", 5.0),
        magsac_confidence=output_config.get("magsac_confidence", 0.999),
        magsac_max_iters=output_config.get("magsac_max_iters", 10000),
    )

    for pair in dataset:
        drone_image = load_rgb(pair.drone_image_path)
        satellite_image = load_rgb(pair.satellite_image_path)

        drone_image, drone_meta = pipeline(drone_image, pair.drone_meta)
        satellite_image, satellite_meta = pipeline(satellite_image, pair.satellite_meta)

        prepared = matcher.prepare_input(drone_image, satellite_image, {"drone": drone_meta, "satellite": satellite_meta})
        result = matcher.match(prepared)
        if result.metadata is None:
            result.metadata = {}
        result.metadata.setdefault("drone_meta", drone_meta)
        result.metadata.setdefault("satellite_meta", satellite_meta)
        result.metadata.setdefault("model", matcher.name)

        writer.write_pair(pair, result, drone_image, satellite_image)

    writer.finalize()
    return output_path
