from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import MAConfig, WorkspacePaths
from .dataset import IMAGE_FIELDS, parse_xml, update_image_manifest
from .io_utils import read_csv, resolve_manifest_path, write_csv
from .policy import MAPolicy
from .retina import analysis_config_signature, analyze_retina, load_analysis, save_analysis


INSTANCE_FIELDS = [
    "instance_id", "image_id", "split", "lesion_class", "component_label", "mask_path",
    "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax", "centroid_x", "centroid_y",
    "area", "area_normalized", "perimeter", "circularity", "shape_eccentricity", "xml_box_index", "xml_bbox",
    "centroid_vessel_distance", "centroid_vessel_distance_normalized",
    "boundary_vessel_distance", "boundary_vessel_distance_normalized",
    "retinal_eccentricity", "local_vessel_density", "local_luminance", "local_contrast",
    "boundary_gradient", "distance_decile", "qc_status", "eligible_donor",
]


def _load_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read image: {path}")
    return image


def _analysis_cache(paths: WorkspacePaths, split: str, image_id: str) -> Path:
    return paths.analysis / "images" / split / f"{image_id}.npz"


def _robust_summary(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return {"median": float("nan"), "iqr": float("nan"), "p2_5": float("nan"), "p97_5": float("nan")}
    q25, median, q75 = np.percentile(finite, [25, 50, 75])
    return {
        "median": float(median),
        "iqr": float(max(q75 - q25, 1e-9)),
        "p2_5": float(np.percentile(finite, 2.5)),
        "p97_5": float(np.percentile(finite, 97.5)),
    }


def _build_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = [
        row for row in rows
        if row["split"] == "train" and row["qc_status"] == "accepted"
    ]
    if not accepted:
        raise ValueError("no accepted training MA instances")
    metric_names = [
        "centroid_vessel_distance_normalized",
        "boundary_vessel_distance_normalized",
        "retinal_eccentricity",
        "local_vessel_density",
        "local_luminance",
        "local_contrast",
        "area_normalized",
        "circularity",
        "shape_eccentricity",
        "boundary_gradient",
    ]
    stats: dict[str, Any] = {"accepted_training_instances": len(accepted), "metrics": {}}
    for name in metric_names:
        values = np.asarray([float(row[name]) for row in accepted], dtype=np.float64)
        stats["metrics"][name] = _robust_summary(values)
    distances = np.asarray(
        [float(row["centroid_vessel_distance_normalized"]) for row in accepted], dtype=np.float64
    )
    edges = np.unique(np.quantile(distances[np.isfinite(distances)], np.linspace(0, 1, 11)))
    if len(edges) < 3:
        raise ValueError("insufficient vessel-distance variation to form placement bins")
    stats["distance_edges"] = [float(value) for value in edges]
    return stats


def _assign_decile(value: float, edges: list[float]) -> int:
    return int(np.clip(np.searchsorted(edges[1:-1], value, side="right"), 0, len(edges) - 2))


def run_analysis(
    paths: WorkspacePaths,
    config: MAConfig,
    donor_limit: int | None = None,
    target_limit: int | None = None,
) -> dict[str, int]:
    image_manifest_path = paths.manifests / "image_manifest.csv"
    source_manifest_path = paths.manifests / "lesion_sources.csv"
    if not image_manifest_path.exists() or not source_manifest_path.exists():
        raise FileNotFoundError("run prepare before analyze")
    image_rows: list[dict[str, Any]] = read_csv(image_manifest_path)
    source_rows = read_csv(source_manifest_path)
    policy = MAPolicy(config)
    instance_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    expected_signature = analysis_config_signature(config)

    selected_sources = source_rows if donor_limit is None else source_rows[:donor_limit]
    for source in selected_sources:
        image_id = source["image_id"]
        split = source["split"]
        image_path = resolve_manifest_path(source["image_path"], paths.dataset)
        image = _load_bgr(image_path)
        cache_path = _analysis_cache(paths, split, image_id)
        try:
            analysis = load_analysis(cache_path) if cache_path.exists() else None
            if analysis is None or analysis.config_signature != expected_signature:
                analysis = analyze_retina(image, config)
                save_analysis(cache_path, analysis)
        except ValueError as error:
            failures.append(
                {"image_id": image_id, "split": split, "stage": "donor_retina", "reason": str(error)}
            )
            continue
        mask_path = resolve_manifest_path(source["mask_ma_path"], paths.dataset)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"could not read MA mask: {mask_path}")
        _, _, boxes = parse_xml(resolve_manifest_path(source["xml_path"], paths.dataset))
        instance_rows.extend(
            policy.extract_instances(
                image_id,
                split,
                image,
                mask,
                boxes["MA"],
                analysis,
                paths.analysis / "instance_masks" / split,
            )
        )

    stats = _build_stats(instance_rows)
    stats["analysis_config_signature"] = expected_signature
    edges = stats["distance_edges"]
    for row in instance_rows:
        value = float(row["centroid_vessel_distance_normalized"])
        row["distance_decile"] = _assign_decile(value, edges) if math.isfinite(value) else ""
    write_csv(paths.manifests / "lesion_instances.csv", instance_rows, INSTANCE_FIELDS)

    # A grade-0 image can still appear in the separately partitioned lesion
    # task. Exclude every lesion-task image from the normal target pool to
    # prevent pathology contamination and cross-task validation/test leakage.
    lesion_image_ids = {row["image_id"] for row in source_rows}
    targets = [
        row for row in image_rows
        if row["split"] == "train"
        and row["grade"] == "0"
        and row["image_id"] not in lesion_image_ids
    ]
    if target_limit is not None:
        targets = targets[:target_limit]
    targets_by_id = {row["image_id"]: row for row in targets}
    successful_targets = 0
    for row in image_rows:
        if row["image_id"] not in targets_by_id:
            continue
        image_path = resolve_manifest_path(row["image_path"], paths.dataset)
        cache_path = _analysis_cache(paths, "train", row["image_id"])
        try:
            analysis = load_analysis(cache_path) if cache_path.exists() else None
            if analysis is None or analysis.config_signature != expected_signature:
                image = _load_bgr(image_path)
                analysis = analyze_retina(image, config)
                save_analysis(cache_path, analysis)
            row.update(
                {
                    "fov_center_x": analysis.fov.center_x / analysis.scale,
                    "fov_center_y": analysis.fov.center_y / analysis.scale,
                    "fov_radius": analysis.fov.radius / analysis.scale,
                    "fov_confidence": analysis.fov.confidence,
                    "analysis_path": str(cache_path.resolve()),
                    "analysis_status": "ready" if analysis.optic_disc_confidence >= 0.55 else "low_disc_confidence",
                }
            )
            if row["analysis_status"] == "ready":
                successful_targets += 1
        except ValueError as error:
            row["analysis_status"] = f"rejected:{error}"
            failures.append(
                {
                    "image_id": row["image_id"],
                    "split": row["split"],
                    "stage": "target_retina",
                    "reason": str(error),
                }
            )
    update_image_manifest(image_manifest_path, image_rows)
    paths.analysis.mkdir(parents=True, exist_ok=True)
    (paths.analysis / "analysis_stats.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8"
    )
    (paths.analysis / "analysis_failures.json").write_text(
        json.dumps(failures, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {
        "sources_analyzed": len(selected_sources),
        "instances": len(instance_rows),
        "accepted_training_instances": int(stats["accepted_training_instances"]),
        "targets_ready": successful_targets,
    }
