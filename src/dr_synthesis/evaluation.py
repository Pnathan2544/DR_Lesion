from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.stats import wasserstein_distance

from .config import WorkspacePaths
from .io_utils import read_csv, read_jsonl, resolve_manifest_path, write_csv


def _finite(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def _real_real_envelope(values: np.ndarray, seed: int, iterations: int = 1000) -> float:
    if len(values) < 10:
        return float("nan")
    rng = np.random.default_rng(seed)
    distances: list[float] = []
    half = max(5, len(values) // 2)
    for _ in range(iterations):
        left = rng.choice(values, size=half, replace=True)
        right = rng.choice(values, size=half, replace=True)
        distances.append(float(wasserstein_distance(left, right)))
    return float(np.percentile(distances, 95))


def automated_evaluation(paths: WorkspacePaths, run: str, seed: int = 20260720) -> dict[str, Any]:
    records = list(read_jsonl(paths.outputs / run / "synthesis.jsonl"))
    if not records:
        raise ValueError(f"no accepted synthesis records for run {run!r}")
    real_rows = [
        row for row in read_csv(paths.manifests / "lesion_instances.csv")
        if row["split"] == "train" and row["qc_status"] == "accepted"
    ]
    mappings = {
        "vessel_distance": ("centroid_vessel_distance_normalized", "target_distance_normalized"),
        "area": ("area_normalized", "mask_area_normalized"),
        "contrast": ("local_contrast", "local_contrast"),
    }
    distribution_results: dict[str, Any] = {}
    for index, (name, (real_key, synthetic_key)) in enumerate(mappings.items()):
        real = _finite([float(row[real_key]) for row in real_rows])
        synthetic = _finite([float(row[synthetic_key]) for row in records])
        discrepancy = float(wasserstein_distance(real, synthetic))
        envelope = _real_real_envelope(real, seed + index)
        distribution_results[name] = {
            "wasserstein": discrepancy,
            "real_real_p95": envelope,
            "pass": bool(math.isfinite(envelope) and discrepancy <= envelope),
        }
    report = {
        "run": run,
        "accepted": len(records),
        "hard_gates_pass": all(row.get("status") == "accepted" for row in records),
        "distribution_checks": distribution_results,
        "mean_distance_error_normalized": float(
            np.mean([float(row["distance_error_normalized"]) for row in records])
        ),
        "mean_seam_color": float(np.mean([float(row["seam_color"]) for row in records])),
        "mean_seam_gradient": float(np.mean([float(row["seam_gradient"]) for row in records])),
        "automated_pass": all(item["pass"] for item in distribution_results.values()),
        "clinical_status": "research-grade; expert and downstream gates pending",
    }
    report_path = paths.outputs / run / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _crop_around_mask(image: np.ndarray, mask: np.ndarray, margin: int = 64) -> np.ndarray:
    ys, xs = np.nonzero(mask > 0)
    if not len(xs):
        raise ValueError("cannot crop an empty lesion mask")
    x0, x1 = max(0, int(xs.min()) - margin), min(image.shape[1], int(xs.max()) + margin + 1)
    y0, y1 = max(0, int(ys.min()) - margin), min(image.shape[0], int(ys.max()) + margin + 1)
    return image[y0:y1, x0:x1]


def _resize_fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def _write_review_image(path: Path, image: np.ndarray, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = _resize_fit(image, size[0], size[1])
    if not cv2.imwrite(str(path), rendered, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise IOError(f"failed to write review image: {path}")


def _contact_sheets(
    review_root: Path,
    public_rows: list[dict[str, str]],
    column: str,
    prefix: str,
    cell_size: int,
) -> None:
    per_page = 16
    for page_index in range(0, len(public_rows), per_page):
        page_rows = public_rows[page_index : page_index + per_page]
        canvas = np.full((4 * (cell_size + 28), 4 * cell_size, 3), 245, dtype=np.uint8)
        for index, row in enumerate(page_rows):
            image = cv2.imread(str(review_root / row[column]), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"missing review image: {row[column]}")
            cell = _resize_fit(image, cell_size, cell_size)
            y = (index // 4) * (cell_size + 28)
            x = (index % 4) * cell_size
            canvas[y : y + cell_size, x : x + cell_size] = cell
            cv2.putText(
                canvas,
                row["review_code"],
                (x + 5, y + cell_size + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
        output = review_root / "sheets" / f"{prefix}_{page_index // per_page + 1:03d}.jpg"
        output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def make_review_set(
    paths: WorkspacePaths,
    run: str,
    count: int = 100,
    seed: int = 20260720,
) -> dict[str, int]:
    synthetic = list(read_jsonl(paths.outputs / run / "synthesis.jsonl"))
    if len(synthetic) < count:
        raise ValueError(f"run has {len(synthetic)} accepted images; {count} required for review")
    rng = np.random.default_rng(seed)
    synthetic = [synthetic[index] for index in rng.permutation(len(synthetic))[:count]]
    instances = {
        row["instance_id"]: row for row in read_csv(paths.manifests / "lesion_instances.csv")
    }
    sources = {row["image_id"]: row for row in read_csv(paths.manifests / "lesion_sources.csv")}
    items: list[dict[str, Any]] = []
    for record in synthetic:
        image = cv2.imread(record["output_image"], cv2.IMREAD_COLOR)
        mask = cv2.imread(record["output_mask"], cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise ValueError("synthetic review input is missing")
        items.append({"kind": "synthetic", "source_id": record["pair_index"], "image": image, "crop": _crop_around_mask(image, mask)})
        donor = instances[record["donor_instance_id"]]
        source = sources[donor["image_id"]]
        real_image = cv2.imread(
            str(resolve_manifest_path(source["image_path"], paths.dataset)), cv2.IMREAD_COLOR
        )
        if real_image is None:
            raise ValueError(f"missing real control image: {donor['image_id']}")
        x0, y0, x1, y1 = [int(donor[key]) for key in ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")]
        real_mask = np.zeros(real_image.shape[:2], dtype=np.uint8)
        exact = cv2.imread(donor["mask_path"], cv2.IMREAD_GRAYSCALE)
        real_mask[y0:y1, x0:x1] = exact
        items.append({"kind": "real", "source_id": donor["instance_id"], "image": real_image, "crop": _crop_around_mask(real_image, real_mask)})
    order = rng.permutation(len(items))
    review_root = paths.outputs / run / "review"
    public_rows: list[dict[str, str]] = []
    key_rows: list[dict[str, str]] = []
    for public_index, item_index in enumerate(order, start=1):
        item = items[int(item_index)]
        code = f"R{public_index:04d}"
        full_rel = f"full/{code}.jpg"
        crop_rel = f"crop/{code}.jpg"
        _write_review_image(review_root / full_rel, item["image"], (1024, 1024))
        _write_review_image(review_root / crop_rel, item["crop"], (256, 256))
        public_rows.append({"review_code": code, "full_image": full_rel, "crop_image": crop_rel})
        key_rows.append({"review_code": code, "kind": item["kind"], "source_id": str(item["source_id"])})
    write_csv(review_root / "review_manifest.csv", public_rows, ["review_code", "full_image", "crop_image"])
    write_csv(review_root / "review_key.csv", key_rows, ["review_code", "kind", "source_id"])
    template_rows = [
        {
            "reader_id": "",
            "review_code": row["review_code"],
            "ma_identity_0_or_1": "",
            "morphology_1_to_5": "",
            "vessel_relationship_1_to_5": "",
            "artifact_free_1_to_5": "",
            "anatomical_plausibility_1_to_5": "",
            "notes": "",
        }
        for row in public_rows
    ]
    write_csv(
        review_root / "ratings_template.csv",
        template_rows,
        [
            "reader_id", "review_code", "ma_identity_0_or_1", "morphology_1_to_5",
            "vessel_relationship_1_to_5", "artifact_free_1_to_5",
            "anatomical_plausibility_1_to_5", "notes",
        ],
    )
    _contact_sheets(review_root, public_rows, "crop_image", "crops", 256)
    _contact_sheets(review_root, public_rows, "full_image", "full", 256)
    return {"synthetic": count, "real": count, "total": len(items)}


def _wilson_lower(successes: int, total: int, z: float = 1.959963984540054) -> float:
    if total == 0:
        return 0.0
    p = successes / total
    denominator = 1.0 + z * z / total
    center = p + z * z / (2.0 * total)
    margin = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    return (center - margin) / denominator


def _cohen_kappa(left: list[int], right: list[int]) -> float:
    if len(left) != len(right) or not left:
        return float("nan")
    observed = float(np.mean(np.asarray(left) == np.asarray(right)))
    lp, rp = float(np.mean(left)), float(np.mean(right))
    expected = lp * rp + (1.0 - lp) * (1.0 - rp)
    return (observed - expected) / (1.0 - expected) if expected < 1.0 else 1.0


def evaluate_expert_ratings(paths: WorkspacePaths, run: str, ratings_path: Path) -> dict[str, Any]:
    review_root = paths.outputs / run / "review"
    key = {row["review_code"]: row for row in read_csv(review_root / "review_key.csv")}
    ratings = read_csv(ratings_path)
    readers = sorted({row["reader_id"] for row in ratings if row["reader_id"]})
    if len(readers) < 2:
        raise ValueError("expert gate requires ratings from at least two readers")
    synthetic = [row for row in ratings if key.get(row["review_code"], {}).get("kind") == "synthetic"]
    if not synthetic:
        raise ValueError("ratings contain no synthetic review items")
    plausible = [
        int(row["ma_identity_0_or_1"]) == 1
        and int(row["anatomical_plausibility_1_to_5"]) >= 4
        for row in synthetic
    ]
    successes = sum(plausible)
    lower = _wilson_lower(successes, len(plausible))
    by_reader: dict[str, dict[str, int]] = {}
    for reader in readers:
        rows = [row for row in synthetic if row["reader_id"] == reader]
        values = [
            int(row["ma_identity_0_or_1"]) == 1
            and int(row["anatomical_plausibility_1_to_5"]) >= 4
            for row in rows
        ]
        by_reader[reader] = {"plausible": sum(values), "rated": len(values)}
    first, second = readers[:2]
    first_map = {
        row["review_code"]: int(row["ma_identity_0_or_1"]) == 1
        and int(row["anatomical_plausibility_1_to_5"]) >= 4
        for row in synthetic if row["reader_id"] == first
    }
    second_map = {
        row["review_code"]: int(row["ma_identity_0_or_1"]) == 1
        and int(row["anatomical_plausibility_1_to_5"]) >= 4
        for row in synthetic if row["reader_id"] == second
    }
    shared = sorted(set(first_map) & set(second_map))
    kappa = _cohen_kappa(
        [int(first_map[code]) for code in shared], [int(second_map[code]) for code in shared]
    )
    rate = successes / len(plausible)
    report = {
        "readers": readers,
        "synthetic_ratings": len(plausible),
        "plausible_rate": rate,
        "wilson_95_lower": lower,
        "cohen_kappa_first_two_readers": kappa,
        "by_reader": by_reader,
        "expert_gate_pass": rate >= 0.90 and lower > 0.80,
    }
    (review_root / "expert_evaluation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def write_clinical_utility_protocol(paths: WorkspacePaths, run: str) -> Path:
    protocol = {
        "status": "pending external model experiment",
        "data_rule": "train on DDR train only; tune on validation; open test once configuration is locked",
        "arms": ["real_only", "real_plus_conventional", "real_plus_conventional_plus_synthetic"],
        "seeds": [20260720, 20260721, 20260722],
        "primary_metrics": ["MA_AUPR", "FROC_sensitivity"],
        "secondary_metrics": ["Dice", "false_positives_per_image"],
        "pass_rule": "paired 95% CI for primary improvement excludes zero and no material secondary degradation",
        "claim_boundary": "research-grade until expert and downstream gates both pass",
    }
    path = paths.outputs / run / "clinical_utility_protocol.json"
    path.write_text(json.dumps(protocol, indent=2, sort_keys=True), encoding="utf-8")
    return path
