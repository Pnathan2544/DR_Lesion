from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

from .config import MAConfig, WorkspacePaths
from .synthesis import build_pair_schedule, run_synthesis, write_schedule


def ablation_variants(base: MAConfig) -> list[dict[str, Any]]:
    return [
        {"name": "resolution_native", "config": base, "resolution": "native", "vessel": "clean"},
        {"name": "resolution_512", "config": base, "resolution": "512", "vessel": "clean"},
        {"name": "placement_random", "config": replace(base, placement="random"), "resolution": "native", "vessel": "clean"},
        {"name": "placement_vessel", "config": replace(base, placement="vessel"), "resolution": "native", "vessel": "clean"},
        {"name": "placement_contextual", "config": replace(base, placement="contextual"), "resolution": "native", "vessel": "clean"},
        {"name": "vessel_raw", "config": base, "resolution": "native", "vessel": "raw"},
        {"name": "vessel_clean", "config": base, "resolution": "native", "vessel": "clean"},
        {"name": "color_off", "config": replace(base, color_match=False), "resolution": "native", "vessel": "clean"},
        {"name": "color_on", "config": replace(base, color_match=True), "resolution": "native", "vessel": "clean"},
        {"name": "blend_alpha", "config": replace(base, blend="alpha"), "resolution": "native", "vessel": "clean"},
        {"name": "blend_normal", "config": replace(base, blend="normal"), "resolution": "native", "vessel": "clean"},
        {"name": "blend_mixed", "config": replace(base, blend="mixed"), "resolution": "native", "vessel": "clean"},
        {"name": "support_exact", "config": replace(base, mask_support="exact"), "resolution": "native", "vessel": "clean"},
        {"name": "support_dilate1", "config": replace(base, mask_support="dilate1"), "resolution": "native", "vessel": "clean"},
        {"name": "support_dilate2", "config": replace(base, mask_support="dilate2"), "resolution": "native", "vessel": "clean"},
    ]


def run_ablations(
    paths: WorkspacePaths,
    config: MAConfig,
    count: int,
    seed: int,
    names: set[str] | None = None,
    run: str = "ablations",
) -> dict[str, dict[str, int]]:
    root = paths.outputs / run
    root.mkdir(parents=True, exist_ok=True)
    schedule_path = root / "pairs.jsonl"
    if not schedule_path.exists():
        write_schedule(
            schedule_path,
            build_pair_schedule(
                paths,
                count,
                seed,
                oversample=1,
                max_donor_reuse=config.max_donor_reuse,
            ),
        )
    variants = ablation_variants(config)
    if names:
        unknown = names - {variant["name"] for variant in variants}
        if unknown:
            raise ValueError(f"unknown ablation variants: {sorted(unknown)}")
        variants = [variant for variant in variants if variant["name"] in names]
    matrix: list[dict[str, Any]] = []
    results: dict[str, dict[str, int]] = {}
    for variant in variants:
        name = variant["name"]
        variant_config: MAConfig = variant["config"]
        matrix.append(
            {
                "name": name,
                "config": variant_config.to_dict(),
                "resolution": variant["resolution"],
                "vessel": variant["vessel"],
            }
        )
        results[name] = run_synthesis(
            paths,
            variant_config,
            count,
            seed,
            run=f"{run}/{name}",
            pairs_path=schedule_path,
            strict_pairs=True,
            vessel_variant=variant["vessel"],
            output_resolution=variant["resolution"],
        )
    (root / "ablation_matrix.json").write_text(
        json.dumps(matrix, indent=2, sort_keys=True), encoding="utf-8"
    )
    return results
