from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_image_files(root: Path, suffixes: Optional[Iterable[str]] = None) -> List[Path]:
    if suffixes is None:
        suffixes = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    return sorted(
        [path for path in root.iterdir() if path.suffix.lower() in suffixes and path.is_file()],
        key=lambda p: p.name,
    )


def resolve_existing_path(candidates: Iterable[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    candidate_list = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Cannot find {label}. Checked: {candidate_list}")
