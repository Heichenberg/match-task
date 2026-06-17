from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LIGHTGLUE_ROOT = REPO_ROOT / "models" / "LightGlue"
if str(LIGHTGLUE_ROOT) not in sys.path:
    sys.path.insert(0, str(LIGHTGLUE_ROOT))

from utils.file import ensure_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune LightGlue from pseudo labels.")
    parser.add_argument("--label-dir", type=Path, default=Path("outputs/lightglue_pseudo_labels/labels"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lightglue_pseudo_finetune"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--min-matches", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from lightglue import LightGlue
    from lightglue.lightglue import normalize_keypoints

    device = resolve_device(args.device, torch)
    output_dir = ensure_directory(args.output_dir)
    checkpoint_dir = ensure_directory(output_dir / "checkpoints")

    samples = load_samples(args.label_dir, args.min_matches, torch, device)
    if not samples:
        raise RuntimeError(f"No pseudo-label samples with at least {args.min_matches} matches.")

    matcher = LightGlue(
        features="superpoint",
        depth_confidence=-1,
        width_confidence=-1,
        filter_threshold=0.1,
    ).to(device)
    matcher.train()

    optimizer = torch.optim.AdamW(matcher.parameters(), lr=args.lr, weight_decay=1e-4)
    rows = []
    for epoch in range(1, args.epochs + 1):
        epoch_losses = []
        for sample in samples:
            optimizer.zero_grad(set_to_none=True)
            scores = assignment_scores(matcher, sample, normalize_keypoints)
            matches = sample["matches"]
            positive_loss = -scores[0, matches[:, 0], matches[:, 1]].mean()
            loss = positive_loss
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        row = {
            "epoch": epoch,
            "samples": len(samples),
            "mean_loss": f"{float(np.mean(epoch_losses)):.6f}",
        }
        rows.append(row)
        print(row)

    checkpoint_path = checkpoint_dir / "lightglue_pseudo_finetuned.pth"
    torch.save(
        {
            "state_dict": matcher.state_dict(),
            "epochs": args.epochs,
            "lr": args.lr,
            "samples": [sample["name"] for sample in samples],
        },
        checkpoint_path,
    )
    write_csv(output_dir / "training_log.csv", rows)
    print(f"Wrote {checkpoint_path}")
    print(f"Wrote {output_dir / 'training_log.csv'}")


def resolve_device(device_arg: str, torch_module: object):
    if device_arg == "cuda":
        if not torch_module.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch_module.device("cuda")
    if device_arg == "cpu":
        return torch_module.device("cpu")
    return torch_module.device("cuda" if torch_module.cuda.is_available() else "cpu")


def load_samples(label_dir: Path, min_matches: int, torch_module: object, device: object) -> List[Dict[str, object]]:
    samples = []
    for path in sorted(label_dir.glob("*.npz")):
        data = np.load(path)
        matches_np = data["matches"].astype(np.int64)
        if len(matches_np) < min_matches:
            continue
        sample = {
            "name": path.stem,
            "keypoints0": torch_module.from_numpy(data["keypoints0"]).float().unsqueeze(0).to(device),
            "keypoints1": torch_module.from_numpy(data["keypoints1"]).float().unsqueeze(0).to(device),
            "descriptors0": torch_module.from_numpy(data["descriptors0"]).float().unsqueeze(0).to(device),
            "descriptors1": torch_module.from_numpy(data["descriptors1"]).float().unsqueeze(0).to(device),
            "image_size0": torch_module.from_numpy(data["image_size0"]).float().unsqueeze(0).to(device),
            "image_size1": torch_module.from_numpy(data["image_size1"]).float().unsqueeze(0).to(device),
            "matches": torch_module.from_numpy(matches_np).long().to(device),
        }
        samples.append(sample)
    return samples


def assignment_scores(matcher: object, sample: Dict[str, object], normalize_keypoints: object):
    data0 = {
        "keypoints": sample["keypoints0"],
        "descriptors": sample["descriptors0"],
        "image_size": sample["image_size0"],
    }
    data1 = {
        "keypoints": sample["keypoints1"],
        "descriptors": sample["descriptors1"],
        "image_size": sample["image_size1"],
    }
    kpts0 = normalize_keypoints(data0["keypoints"], data0["image_size"]).clone()
    kpts1 = normalize_keypoints(data1["keypoints"], data1["image_size"]).clone()
    desc0 = data0["descriptors"].detach().contiguous()
    desc1 = data1["descriptors"].detach().contiguous()
    desc0 = matcher.input_proj(desc0)
    desc1 = matcher.input_proj(desc1)
    encoding0 = matcher.posenc(kpts0)
    encoding1 = matcher.posenc(kpts1)
    for layer in matcher.transformers:
        desc0, desc1 = layer(desc0, desc1, encoding0, encoding1)
    scores, _ = matcher.log_assignment[-1](desc0, desc1)
    return scores


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
