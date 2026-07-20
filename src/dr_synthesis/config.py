from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MAConfig:
    analysis_retinal_diameter: int = 1024
    clahe_clip_limit: float = 3.0
    clahe_grid_size: int = 8
    frangi_sigma_min: int = 1
    frangi_sigma_max: int = 5
    frangi_threshold: float = 0.01
    vessel_min_component_area: int = 50
    vessel_min_component_extent: int = 5
    candidate_samples: int = 5000
    rotation_degrees: float = 15.0
    scale_min: float = 0.9
    scale_max: float = 1.1
    max_donor_reuse: int = 3
    pilot_count: int = 100
    seed: int = 20260720
    blend: str = "alpha"
    placement: str = "contextual"
    color_match: bool = True
    mask_support: str = "dilate1"

    @classmethod
    def load(cls, path: Path | None) -> "MAConfig":
        if path is None:
            return cls()
        payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {unknown}")
        config = cls(**payload)
        config.validate()
        return config

    def validate(self) -> None:
        if self.analysis_retinal_diameter < 256:
            raise ValueError("analysis_retinal_diameter must be at least 256")
        if not (0 < self.scale_min <= self.scale_max):
            raise ValueError("invalid scale range")
        if self.blend not in {"alpha", "normal", "mixed"}:
            raise ValueError(f"unsupported blend mode: {self.blend}")
        if self.placement not in {"random", "vessel", "contextual"}:
            raise ValueError(f"unsupported placement mode: {self.placement}")
        if self.mask_support not in {"exact", "dilate1", "dilate2"}:
            raise ValueError(f"unsupported mask support: {self.mask_support}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkspacePaths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def dataset(self) -> Path:
        return self.raw / "DDR-dataset"

    @property
    def derived(self) -> Path:
        return self.root / "data" / "derived"

    @property
    def manifests(self) -> Path:
        return self.derived / "manifests"

    @property
    def analysis(self) -> Path:
        return self.derived / "analysis"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def assembled_archive(self) -> Path:
        return self.raw / "DDR-dataset.assembled.zip"

    @classmethod
    def from_root(cls, root: str | Path) -> "WorkspacePaths":
        return cls(Path(root).resolve())
