from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .config import MAConfig, WorkspacePaths
from . import __version__
from .io_utils import append_jsonl, read_csv, read_jsonl, resolve_manifest_path, sha256_file
from .policy import MAPolicy
from .retina import RetinaAnalysis, analysis_config_signature, load_analysis, point_features


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read image: {path}")
    return image


def _read_stats(paths: WorkspacePaths) -> dict[str, Any]:
    path = paths.analysis / "analysis_stats.json"
    if not path.exists():
        raise FileNotFoundError("analysis statistics are missing; run analyze first")
    return json.loads(path.read_text(encoding="utf-8"))


def _decile(value: float, edges: list[float]) -> int:
    return int(np.clip(np.searchsorted(edges[1:-1], value, side="right"), 0, len(edges) - 2))


def build_pair_schedule(
    paths: WorkspacePaths,
    count: int,
    seed: int,
    oversample: int = 5,
    max_donor_reuse: int = 3,
) -> list[dict[str, Any]]:
    instances = [
        row for row in read_csv(paths.manifests / "lesion_instances.csv")
        if row["split"] == "train"
        and row["qc_status"] == "accepted"
        and _as_bool(row["eligible_donor"])
    ]
    targets = [
        row for row in read_csv(paths.manifests / "image_manifest.csv")
        if row["split"] == "train"
        and row["grade"] == "0"
        and row["analysis_status"] == "ready"
    ]
    if not instances:
        raise ValueError("no eligible MA donors")
    if len(targets) < count:
        raise ValueError(f"only {len(targets)} ready unique targets for requested count {count}")
    rng = np.random.default_rng(seed)
    donor_order = rng.permutation(len(instances))
    target_order = rng.permutation(len(targets))
    max_pairs = min(len(targets), max(count, count * oversample))
    reuse: dict[str, int] = {}
    schedule: list[dict[str, Any]] = []
    donor_cursor = 0
    for pair_index, target_index in enumerate(target_order[:max_pairs]):
        selected: dict[str, str] | None = None
        for _ in range(len(instances) * 2):
            donor = instances[int(donor_order[donor_cursor % len(donor_order)])]
            donor_cursor += 1
            used = reuse.get(donor["instance_id"], 0)
            if used < max_donor_reuse:
                selected = donor
                reuse[donor["instance_id"]] = used + 1
                break
        if selected is None:
            break
        target = targets[int(target_index)]
        schedule.append(
            {
                "pair_index": pair_index,
                "seed": seed + pair_index,
                "donor_instance_id": selected["instance_id"],
                "target_image_id": target["image_id"],
            }
        )
    if len(schedule) < count:
        raise ValueError("donor reuse limit prevents constructing the requested schedule")
    return schedule


def write_schedule(path: Path, schedule: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in schedule:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    temporary.replace(path)


def _source_patch(
    image: np.ndarray,
    instance: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    x0, y0, x1, y1 = [int(instance[key]) for key in ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")]
    exact = cv2.imread(instance["mask_path"], cv2.IMREAD_GRAYSCALE)
    if exact is None or exact.shape != (y1 - y0, x1 - x0):
        raise ValueError(f"invalid stored instance mask: {instance['mask_path']}")
    radius = math.sqrt(max(float(instance["area"]), 1.0) / math.pi)
    margin = max(8, round(2.0 * radius))
    px0, py0 = max(0, x0 - margin), max(0, y0 - margin)
    px1, py1 = min(image.shape[1], x1 + margin), min(image.shape[0], y1 + margin)
    patch = image[py0:py1, px0:px1].copy()
    mask = np.zeros(patch.shape[:2], dtype=np.uint8)
    ox, oy = x0 - px0, y0 - py0
    mask[oy : oy + exact.shape[0], ox : ox + exact.shape[1]] = exact
    return patch, mask, (px0, py0, px1, py1)


def _candidate_points(
    analysis: RetinaAnalysis,
    patch_shape: tuple[int, int],
    native_shape: tuple[int, int],
    rng: np.random.Generator,
    samples: int,
    vessel_variant: str,
) -> list[dict[str, float]]:
    patch_h, patch_w = patch_shape
    native_h, native_w = native_shape
    native_radius = analysis.fov.radius / analysis.scale
    native_cx = analysis.fov.center_x / analysis.scale
    native_cy = analysis.fov.center_y / analysis.scale
    safe_radius = native_radius - 0.5 * math.hypot(patch_w, patch_h) - 2
    if safe_radius <= 0:
        return []
    vessel_mask = analysis.vessel_clean if vessel_variant == "clean" else analysis.vessel_raw
    candidates: list[dict[str, float]] = []
    radii = safe_radius * np.sqrt(rng.random(samples))
    angles = rng.uniform(0.0, 2.0 * math.pi, samples)
    xs = native_cx + radii * np.cos(angles)
    ys = native_cy + radii * np.sin(angles)
    for x, y in zip(xs, ys, strict=True):
        if x - patch_w / 2 < 0 or y - patch_h / 2 < 0:
            continue
        if x + patch_w / 2 >= native_w or y + patch_h / 2 >= native_h:
            continue
        ax = int(np.clip(round(x * analysis.scale), 0, vessel_mask.shape[1] - 1))
        ay = int(np.clip(round(y * analysis.scale), 0, vessel_mask.shape[0] - 1))
        if analysis.fov_mask[ay, ax] == 0 or analysis.optic_disc_mask[ay, ax] > 0:
            continue
        if vessel_mask[ay, ax] > 0:
            continue
        candidate = point_features(analysis, float(x), float(y))
        candidate.update({"x": float(x), "y": float(y)})
        candidates.append(candidate)
    return candidates


def _select_candidate(
    candidates: list[dict[str, float]],
    donor: dict[str, str],
    stats: dict[str, Any],
    placement: str,
) -> dict[str, float] | None:
    if not candidates:
        return None
    if placement == "random":
        return candidates[0]
    edges = [float(value) for value in stats["distance_edges"]]
    donor_distance = float(donor["centroid_vessel_distance_normalized"])
    donor_decile = _decile(donor_distance, edges)
    exact = [c for c in candidates if _decile(c["distance_normalized"], edges) == donor_decile]
    pool = exact
    if not pool:
        pool = [
            c for c in candidates
            if abs(_decile(c["distance_normalized"], edges) - donor_decile) == 1
        ]
    if not pool:
        return None
    if placement == "vessel":
        return min(pool, key=lambda c: abs(c["distance_normalized"] - donor_distance))
    metrics = {
        "retinal_eccentricity": "retinal_eccentricity",
        "local_vessel_density": "local_vessel_density",
        "local_luminance": "local_luminance",
    }
    def score(candidate: dict[str, float]) -> float:
        total = 0.0
        for donor_key, candidate_key in metrics.items():
            scale = float(stats["metrics"][donor_key]["iqr"])
            total += ((candidate[candidate_key] - float(donor[donor_key])) / max(scale, 1e-9)) ** 2
        return total
    return min(pool, key=score)


def _warp_binary_with_params(mask: np.ndarray, params: dict[str, float]) -> np.ndarray:
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D(
        (w / 2.0, h / 2.0), params["rotation_degrees"], params["scale"]
    )
    result = cv2.warpAffine(
        mask,
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.where(result > 0, 255, 0).astype(np.uint8)


def _lab_context_match(
    source: np.ndarray,
    target_roi: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ring = (cv2.dilate(support, kernel) > 0) & (support == 0)
    if np.count_nonzero(ring) < 8:
        return source
    source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    target_lab = cv2.cvtColor(target_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    adjusted = source_lab.copy()
    for channel in range(3):
        source_values = source_lab[:, :, channel][ring]
        target_values = target_lab[:, :, channel][ring]
        source_mean, source_std = float(source_values.mean()), float(source_values.std())
        target_mean, target_std = float(target_values.mean()), float(target_values.std())
        ratio = np.clip(target_std / max(source_std, 1.0), 0.75, 1.25)
        adjusted[:, :, channel] = (
            (source_lab[:, :, channel] - source_mean) * ratio + target_mean
        )
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
    return cv2.cvtColor(adjusted, cv2.COLOR_LAB2BGR)


def _place_slices(
    center_x: float,
    center_y: float,
    patch_shape: tuple[int, int],
) -> tuple[slice, slice]:
    height, width = patch_shape
    x0 = round(center_x - width / 2.0)
    y0 = round(center_y - height / 2.0)
    return slice(y0, y0 + height), slice(x0, x0 + width)


def _blend(
    source: np.ndarray,
    target: np.ndarray,
    support: np.ndarray,
    center: tuple[int, int],
    mode: str,
) -> np.ndarray:
    if mode == "alpha":
        output = target.copy()
        ys, xs = _place_slices(center[0], center[1], support.shape)
        alpha = cv2.GaussianBlur(support, (0, 0), 0.8).astype(np.float32) / 255.0
        alpha = alpha[:, :, None]
        roi = output[ys, xs].astype(np.float32)
        output[ys, xs] = np.clip(alpha * source + (1.0 - alpha) * roi, 0, 255).astype(np.uint8)
        return output
    flag = cv2.NORMAL_CLONE if mode == "normal" else cv2.MIXED_CLONE if mode == "mixed" else None
    if flag is None:
        raise ValueError(f"unsupported blend mode: {mode}")
    return cv2.seamlessClone(source, target, support, center, flag)


def _quality_metrics(
    result: np.ndarray,
    target: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
) -> dict[str, float]:
    binary = lesion_mask > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ring = (cv2.dilate(lesion_mask, kernel, iterations=3) > 0) & ~binary
    lesion_values = result[:, :, 1][binary].astype(np.float32)
    ring_values = result[:, :, 1][ring].astype(np.float32)
    contrast = float((ring_values.mean() - lesion_values.mean()) / 255.0) if ring_values.size else float("nan")
    support_ring = (cv2.dilate(support_mask, kernel, iterations=2) > 0) & (support_mask == 0)
    color_delta = np.abs(result.astype(np.float32) - target.astype(np.float32)).mean(axis=2) / 255.0
    seam_color = float(np.mean(color_delta[support_ring])) if np.any(support_ring) else 0.0
    result_green = result[:, :, 1]
    target_green = target[:, :, 1]
    rgx = cv2.Sobel(result_green, cv2.CV_32F, 1, 0, ksize=3)
    rgy = cv2.Sobel(result_green, cv2.CV_32F, 0, 1, ksize=3)
    tgx = cv2.Sobel(target_green, cv2.CV_32F, 1, 0, ksize=3)
    tgy = cv2.Sobel(target_green, cv2.CV_32F, 0, 1, ksize=3)
    gradient_delta = np.abs(cv2.magnitude(rgx, rgy) - cv2.magnitude(tgx, tgy)) / 255.0
    seam_gradient = float(np.mean(gradient_delta[support_ring])) if np.any(support_ring) else 0.0
    changed_lesion = float(np.mean(color_delta[binary])) if np.any(binary) else 0.0
    return {
        "local_contrast": contrast,
        "seam_color": seam_color,
        "seam_gradient": seam_gradient,
        "lesion_change": changed_lesion,
        "mask_area": int(np.count_nonzero(binary)),
    }


def _full_masks(
    native_shape: tuple[int, int],
    lesion_patch: np.ndarray,
    support_patch: np.ndarray,
    center: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    lesion = np.zeros(native_shape, dtype=np.uint8)
    support = np.zeros(native_shape, dtype=np.uint8)
    ys, xs = _place_slices(center[0], center[1], lesion_patch.shape)
    lesion[ys, xs] = lesion_patch
    support[ys, xs] = support_patch
    return lesion, support


def _crop_fov_512(
    image: np.ndarray,
    mask: np.ndarray,
    analysis: RetinaAnalysis,
) -> tuple[np.ndarray, np.ndarray]:
    cx = analysis.fov.center_x / analysis.scale
    cy = analysis.fov.center_y / analysis.scale
    radius = analysis.fov.radius / analysis.scale
    x0, y0 = max(0, round(cx - radius)), max(0, round(cy - radius))
    x1, y1 = min(image.shape[1], round(cx + radius)), min(image.shape[0], round(cy + radius))
    image_crop = image[y0:y1, x0:x1]
    mask_crop = mask[y0:y1, x0:x1]
    return (
        cv2.resize(image_crop, (512, 512), interpolation=cv2.INTER_AREA),
        cv2.resize(mask_crop, (512, 512), interpolation=cv2.INTER_NEAREST),
    )


def synthesize_pair(
    paths: WorkspacePaths,
    config: MAConfig,
    pair: dict[str, Any],
    instances: dict[str, dict[str, str]],
    targets: dict[str, dict[str, str]],
    sources: dict[str, dict[str, str]],
    stats: dict[str, Any],
    vessel_variant: str = "clean",
    output_resolution: str = "native",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    donor = instances[pair["donor_instance_id"]]
    target_row = targets[pair["target_image_id"]]
    source_row = sources[donor["image_id"]]
    if donor["split"] != "train" or target_row["split"] != "train" or target_row["grade"] != "0":
        raise ValueError("split isolation violation")
    donor_image = _load_image(resolve_manifest_path(source_row["image_path"], paths.dataset))
    target_image = _load_image(resolve_manifest_path(target_row["image_path"], paths.dataset))
    donor_analysis = load_analysis(paths.analysis / "images" / "train" / f"{donor['image_id']}.npz")
    target_analysis = load_analysis(Path(target_row["analysis_path"]))
    expected_signature = analysis_config_signature(config)
    if (
        donor_analysis.config_signature != expected_signature
        or target_analysis.config_signature != expected_signature
    ):
        raise ValueError("retinal analysis cache does not match the active configuration; rerun analyze")
    rng = np.random.default_rng(int(pair["seed"]))
    policy = MAPolicy(config)
    source_patch, exact_mask, donor_bounds = _source_patch(donor_image, donor)
    transformed_source, transformed_mask, transform = policy.transform(source_patch, exact_mask, rng)
    support = policy.support_mask(transformed_mask, config.mask_support)
    candidates = _candidate_points(
        target_analysis,
        support.shape,
        target_image.shape[:2],
        rng,
        config.candidate_samples,
        vessel_variant,
    )
    candidate = _select_candidate(candidates, donor, stats, config.placement)
    if candidate is None:
        raise ValueError("no anatomically valid target candidate")
    center = (round(candidate["x"]), round(candidate["y"]))
    ys, xs = _place_slices(center[0], center[1], support.shape)
    target_roi = target_image[ys, xs]
    if target_roi.shape != transformed_source.shape:
        raise ValueError("target ROI is clipped")
    if config.color_match:
        transformed_source = _lab_context_match(transformed_source, target_roi, support)

    native_vessel = cv2.resize(
        donor_analysis.vessel_clean,
        (donor_image.shape[1], donor_image.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    px0, py0, px1, py1 = donor_bounds
    vessel_patch = native_vessel[py0:py1, px0:px1]
    vessel_patch = _warp_binary_with_params(vessel_patch, transform)
    context_pixels = (support > 0) & (transformed_mask == 0)
    donor_vessel_fraction = (
        float(np.mean(vessel_patch[context_pixels] > 0)) if np.any(context_pixels) else 0.0
    )
    if donor_vessel_fraction > 0.10:
        raise ValueError(f"donor vessel leakage risk: {donor_vessel_fraction:.3f}")

    result = _blend(transformed_source, target_image, support, center, config.blend)
    full_lesion, full_support = _full_masks(target_image.shape[:2], transformed_mask, support, center)
    metrics = _quality_metrics(result, target_image, full_lesion, full_support)
    contrast_reference = stats["metrics"]["local_contrast"]
    if not (
        float(contrast_reference["p2_5"]) <= metrics["local_contrast"] <= float(contrast_reference["p97_5"])
    ):
        raise ValueError(f"MA contrast outside real reference: {metrics['local_contrast']:.4f}")
    visibility_floor = max(
        1.0 / 255.0,
        0.25 * abs(float(stats["metrics"]["local_contrast"]["median"])),
    )
    if metrics["lesion_change"] <= visibility_floor:
        raise ValueError("blending erased or failed to alter the MA region")
    if metrics["seam_gradient"] > 1.5 * float(stats["metrics"]["boundary_gradient"]["p97_5"]):
        raise ValueError(f"excessive seam gradient: {metrics['seam_gradient']:.4f}")
    analysis_mask = cv2.resize(
        full_lesion,
        (target_analysis.fov_mask.shape[1], target_analysis.fov_mask.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    if np.any((analysis_mask > 0) & (target_analysis.fov_mask == 0)):
        raise ValueError("placed lesion falls outside the retinal field of view")

    distance_error = abs(
        candidate["distance_normalized"] - float(donor["centroid_vessel_distance_normalized"])
    )
    record: dict[str, Any] = {
        **pair,
        "donor_image_id": donor["image_id"],
        "target_split": target_row["split"],
        "target_grade": int(target_row["grade"]),
        "center_x": center[0],
        "center_y": center[1],
        "donor_distance_normalized": float(donor["centroid_vessel_distance_normalized"]),
        "target_distance_normalized": candidate["distance_normalized"],
        "distance_error_normalized": distance_error,
        "retinal_eccentricity": candidate["retinal_eccentricity"],
        "local_vessel_density": candidate["local_vessel_density"],
        "local_luminance": candidate["local_luminance"],
        "blend": config.blend,
        "placement": config.placement,
        "color_match": config.color_match,
        "mask_support": config.mask_support,
        "vessel_variant": vessel_variant,
        "resolution": output_resolution,
        "donor_vessel_fraction": donor_vessel_fraction,
        **transform,
        **metrics,
        "mask_area_normalized": metrics["mask_area"]
        / max((2.0 * target_analysis.fov.radius / target_analysis.scale) ** 2, 1.0),
        "status": "accepted",
    }
    if output_resolution == "512":
        result, full_lesion = _crop_fov_512(result, full_lesion, target_analysis)
        record["output_mask_area"] = int(np.count_nonzero(full_lesion))
        if record["output_mask_area"] == 0:
            raise ValueError("512 resize erased the MA mask")
    elif output_resolution != "native":
        raise ValueError(f"unknown output resolution: {output_resolution}")
    return result, full_lesion, record


def run_synthesis(
    paths: WorkspacePaths,
    config: MAConfig,
    count: int,
    seed: int,
    run: str,
    pairs_path: Path | None = None,
    strict_pairs: bool = False,
    vessel_variant: str = "clean",
    output_resolution: str = "native",
) -> dict[str, int]:
    if count <= 0:
        raise ValueError("count must be positive")
    run_root = paths.outputs / run
    images_dir = run_root / "images"
    masks_dir = run_root / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "pipeline_version": __version__,
        "count": count,
        "seed": seed,
        "vessel_variant": vessel_variant,
        "output_resolution": output_resolution,
        "config": config.to_dict(),
    }
    run_config_path = run_root / "run_config.json"
    if run_config_path.exists():
        existing_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        if existing_config != run_config:
            raise ValueError(f"run {run!r} already exists with a different configuration")
    else:
        run_config_path.write_text(
            json.dumps(run_config, indent=2, sort_keys=True), encoding="utf-8"
        )
    schedule_path = pairs_path or run_root / "pairs.jsonl"
    if schedule_path.exists():
        schedule = list(read_jsonl(schedule_path))
    else:
        schedule = build_pair_schedule(
            paths,
            count,
            seed,
            oversample=1 if strict_pairs else 5,
            max_donor_reuse=config.max_donor_reuse,
        )
        write_schedule(schedule_path, schedule)
    if strict_pairs:
        schedule = schedule[:count]

    instances = {
        row["instance_id"]: row for row in read_csv(paths.manifests / "lesion_instances.csv")
    }
    targets = {row["image_id"]: row for row in read_csv(paths.manifests / "image_manifest.csv")}
    sources = {row["image_id"]: row for row in read_csv(paths.manifests / "lesion_sources.csv")}
    stats = _read_stats(paths)
    manifest_path = run_root / "synthesis.jsonl"
    rejection_path = run_root / "rejected.jsonl"
    existing = {int(row["pair_index"]): row for row in read_jsonl(manifest_path)}
    rejected = 0
    for pair in schedule:
        pair_index = int(pair["pair_index"])
        if pair_index in existing:
            continue
        if len(existing) >= count and not strict_pairs:
            break
        try:
            image, mask, record = synthesize_pair(
                paths,
                config,
                pair,
                instances,
                targets,
                sources,
                stats,
                vessel_variant=vessel_variant,
                output_resolution=output_resolution,
            )
            stem = f"{pair_index:04d}_{pair['target_image_id']}_{pair['donor_instance_id']}"
            image_path = images_dir / f"{stem}.png"
            mask_path = masks_dir / f"{stem}.png"
            if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise IOError(f"failed to write {image_path}")
            if not cv2.imwrite(str(mask_path), mask):
                raise IOError(f"failed to write {mask_path}")
            record.update(
                {
                    "output_image": str(image_path.resolve()),
                    "output_mask": str(mask_path.resolve()),
                    "output_image_sha256": sha256_file(image_path),
                    "output_mask_sha256": sha256_file(mask_path),
                    "pipeline_version": __version__,
                }
            )
            append_jsonl(manifest_path, record)
            existing[pair_index] = record
        except (ValueError, cv2.error) as error:
            rejected += 1
            append_jsonl(
                rejection_path,
                {**pair, "status": "rejected", "reason": str(error)},
            )
    if len(existing) < count and not strict_pairs:
        raise RuntimeError(
            f"only {len(existing)} of {count} requested composites passed; see {rejection_path}"
        )
    return {"accepted": len(existing), "rejected": rejected, "scheduled": len(schedule)}
