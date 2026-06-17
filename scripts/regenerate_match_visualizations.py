from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from matching.base import MatchResult
from matching.dataset import DatasetLoader
from matching.output import MatchOutputWriter
from preprocess import load_rgb
from preprocess.pipeline import build_default_pipeline
from run_matching import load_config_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate match visualizations from existing JSON results.")
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_path(args.config)
    dataset_config = dict(config.get("dataset", {}))
    preprocess_config = dict(config.get("preprocess", {}))
    output_config = dict(config.get("output", {}))

    dataset_root = dataset_config["root"]
    output_dir = Path(output_config["dir"])
    json_dir = output_dir / "json"
    visualization_dir = output_config.get("visualization_dir")
    if visualization_dir is None:
        visualization_dir = output_dir / "visualization"

    dataset = DatasetLoader(
        dataset_root,
        match_strategy=dataset_config.get("match_strategy", "one_to_one_by_order"),
        max_pairs=dataset_config.get("max_pairs"),
    )
    pipeline = build_default_pipeline(
        max_long_edge=preprocess_config.get("max_long_edge"),
        rotate_uav_by_yaw=preprocess_config.get("rotate_uav_by_yaw", False),
        enhance_point_line_flag=preprocess_config.get("enhance_point_line", False),
        yaw_field=preprocess_config.get("yaw_field"),
    )
    writer = MatchOutputWriter(
        output_dir,
        save_json=False,
        save_visualization=True,
        visualization_dir=visualization_dir,
        magsac_threshold=output_config.get("magsac_threshold", 5.0),
        magsac_confidence=output_config.get("magsac_confidence", 0.999),
        magsac_max_iters=output_config.get("magsac_max_iters", 10000),
    )

    count = 0
    for pair in dataset:
        json_path = json_dir / f"{pair.drone_image_path.stem}.json"
        if not json_path.exists():
            continue
        with json_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        result = MatchResult(
            keypoints_drone=data["keypoints_drone"],
            keypoints_satellite=data["keypoints_satellite"],
            matches=data["matches"],
            scores=data["scores"],
            transform=data.get("transform"),
            metadata=data.get("metadata"),
        )
        drone_image = load_rgb(pair.drone_image_path)
        satellite_image = load_rgb(pair.satellite_image_path)
        drone_image, _ = pipeline(drone_image, pair.drone_meta)
        satellite_image, _ = pipeline(satellite_image, pair.satellite_meta)
        output_path = Path(visualization_dir) / f"{pair.drone_image_path.stem}.jpg"
        writer._write_visualization(output_path, drone_image, satellite_image, result)
        count += 1
    print(f"Regenerated {count} visualizations in {visualization_dir}")


if __name__ == "__main__":
    main()
