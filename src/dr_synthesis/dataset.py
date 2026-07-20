from __future__ import annotations

import csv
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image

from .config import WorkspacePaths
from .io_utils import relative_posix, write_csv


SPLIT_COUNTS = {"train": 6835, "valid": 2733, "test": 4105}
LESION_SPLIT_COUNTS = {"train": 383, "valid": 149, "test": 225}
LESION_CLASSES = ("MA", "HE", "EX", "SE")

IMAGE_FIELDS = [
    "image_id",
    "split",
    "grade",
    "image_path",
    "width",
    "height",
    "fov_center_x",
    "fov_center_y",
    "fov_radius",
    "fov_confidence",
    "analysis_path",
    "analysis_status",
]

LESION_SOURCE_FIELDS = [
    "image_id",
    "split",
    "grading_split",
    "grading_grade",
    "image_path",
    "xml_path",
    "mask_ma_path",
    "mask_he_path",
    "mask_ex_path",
    "mask_se_path",
]


def _split_file(dataset_root: Path, split: str) -> Path:
    return dataset_root / "DR_grading" / f"{split}.txt"


def _parse_grade_file(path: Path) -> list[tuple[str, int]]:
    records: list[tuple[str, int]] = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 2:
                raise ValueError(f"malformed grade row at {path}:{line_number}")
            name, grade_text = parts
            grade = int(grade_text)
            if grade not in range(6):
                raise ValueError(f"unexpected grade {grade} at {path}:{line_number}")
            records.append((name, grade))
    return records


def build_dataset_index(paths: WorkspacePaths, strict: bool = True) -> dict[str, int]:
    dataset_root = paths.dataset
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"extracted dataset not found: {dataset_root}")

    image_rows: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    grades: dict[str, tuple[str, int]] = {}
    for split in ("train", "valid", "test"):
        grade_rows = _parse_grade_file(_split_file(dataset_root, split))
        if strict and len(grade_rows) != SPLIT_COUNTS[split]:
            raise ValueError(
                f"{split} grading count is {len(grade_rows)}, expected {SPLIT_COUNTS[split]}"
            )
        for filename, grade in grade_rows:
            image_id = Path(filename).stem
            if image_id in seen_ids:
                raise ValueError(f"image occurs in multiple grading splits: {image_id}")
            seen_ids.add(image_id)
            grades[image_id] = (split, grade)
            image_path = dataset_root / "DR_grading" / split / filename
            if not image_path.is_file():
                raise FileNotFoundError(f"grading image missing: {image_path}")
            with Image.open(image_path) as image:
                width, height = image.size
            image_rows.append(
                {
                    "image_id": image_id,
                    "split": split,
                    "grade": grade,
                    "image_path": relative_posix(image_path, dataset_root),
                    "width": width,
                    "height": height,
                    "fov_center_x": "",
                    "fov_center_y": "",
                    "fov_radius": "",
                    "fov_confidence": "",
                    "analysis_path": "",
                    "analysis_status": "pending",
                }
            )

    if strict and len(image_rows) != 13673:
        raise ValueError(f"grading image total is {len(image_rows)}, expected 13673")

    source_rows: list[dict[str, str]] = []
    lesion_ids: set[str] = set()
    for split in ("train", "valid", "test"):
        image_dir = dataset_root / "lesion_segmentation" / split / "image"
        label_dirname = "segmentation label" if split == "valid" else "label"
        label_root = dataset_root / "lesion_segmentation" / split / label_dirname
        xml_root = dataset_root / "lesion_detection" / split
        images = sorted(image_dir.glob("*.jpg"))
        if strict and len(images) != LESION_SPLIT_COUNTS[split]:
            raise ValueError(
                f"{split} lesion image count is {len(images)}, expected {LESION_SPLIT_COUNTS[split]}"
            )
        for image_path in images:
            image_id = image_path.stem
            if image_id in lesion_ids:
                raise ValueError(f"lesion image occurs in multiple splits: {image_id}")
            lesion_ids.add(image_id)
            xml_path = xml_root / f"{image_id}.xml"
            if not xml_path.is_file():
                raise FileNotFoundError(f"lesion XML missing: {xml_path}")
            masks: dict[str, Path] = {
                lesion: label_root / lesion / f"{image_id}.tif" for lesion in LESION_CLASSES
            }
            missing = [str(path) for path in masks.values() if not path.is_file()]
            if missing:
                raise FileNotFoundError(f"lesion masks missing for {image_id}: {missing}")
            xml_width, xml_height, _ = parse_xml(xml_path)
            with Image.open(image_path) as image:
                width, height = image.size
            if (width, height) != (xml_width, xml_height):
                raise ValueError(
                    f"image/XML size mismatch for {image_id}: {(width, height)} != {(xml_width, xml_height)}"
                )
            # DDR defines grading and lesion-task splits independently.  They
            # frequently differ, so preserve both rather than treating the
            # grading split as a lesion-data integrity constraint.
            grading_split, grading_grade = grades.get(image_id, ("", ""))
            source_rows.append(
                {
                    "image_id": image_id,
                    "split": split,
                    "grading_split": grading_split,
                    "grading_grade": grading_grade,
                    "image_path": relative_posix(image_path, dataset_root),
                    "xml_path": relative_posix(xml_path, dataset_root),
                    **{
                        f"mask_{lesion.lower()}_path": relative_posix(path, dataset_root)
                        for lesion, path in masks.items()
                    },
                }
            )

    if strict and len(source_rows) != 757:
        raise ValueError(f"lesion source total is {len(source_rows)}, expected 757")
    write_csv(paths.manifests / "image_manifest.csv", image_rows, IMAGE_FIELDS)
    write_csv(paths.manifests / "lesion_sources.csv", source_rows, LESION_SOURCE_FIELDS)
    return {"grading_images": len(image_rows), "lesion_images": len(source_rows)}


def parse_xml(xml_path: Path) -> tuple[int, int, dict[str, list[tuple[int, int, int, int]]]]:
    root = ET.parse(xml_path).getroot()
    width_text = root.findtext("size/width")
    height_text = root.findtext("size/height")
    if not width_text or not height_text:
        raise ValueError(f"XML size missing: {xml_path}")
    boxes: dict[str, list[tuple[int, int, int, int]]] = {name: [] for name in LESION_CLASSES}
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").upper()
        if name not in boxes:
            raise ValueError(f"unknown lesion class {name!r} in {xml_path}")
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"missing bndbox in {xml_path}")
        coordinates = tuple(int(box.findtext(key, "-1")) for key in ("xmin", "ymin", "xmax", "ymax"))
        xmin, ymin, xmax, ymax = coordinates
        if xmin < 0 or ymin < 0 or xmax <= xmin or ymax <= ymin:
            raise ValueError(f"invalid box {coordinates} in {xml_path}")
        # The distributed DDR XML contains exact duplicate objects in a
        # substantial number of files. Canonicalize identical boxes so one
        # mask component is not falsely classified as an ambiguous match.
        if coordinates not in boxes[name]:
            boxes[name].append(coordinates)
    return int(width_text), int(height_text), boxes


def update_image_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    write_csv(path, rows, IMAGE_FIELDS)
