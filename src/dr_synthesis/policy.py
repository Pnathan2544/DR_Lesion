from __future__ import annotations

from abc import ABC, abstractmethod
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import MAConfig
from .retina import RetinaAnalysis, component_shape, point_features


class LesionPolicy(ABC):
    """Lesion-specific extraction and transformation contract."""

    lesion_class: str

    @abstractmethod
    def extract_instances(
        self,
        image_id: str,
        split: str,
        image_bgr: np.ndarray,
        lesion_mask: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
        analysis: RetinaAnalysis,
        mask_output_dir: Path,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def transform(
        self,
        image_patch: np.ndarray,
        lesion_mask: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        raise NotImplementedError

    @abstractmethod
    def support_mask(self, lesion_mask: np.ndarray, mode: str) -> np.ndarray:
        raise NotImplementedError


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - intersection
    return intersection / union if union else 0.0


def _match_box(
    component_box: tuple[int, int, int, int],
    centroid: tuple[float, float],
    boxes: list[tuple[int, int, int, int]],
) -> tuple[int | None, str]:
    cx, cy = centroid
    candidates = [
        (index, box, _bbox_iou(component_box, box))
        for index, box in enumerate(boxes)
        if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]
    ]
    if not candidates:
        candidates = [
            (index, box, _bbox_iou(component_box, box))
            for index, box in enumerate(boxes)
            if _bbox_iou(component_box, box) > 0
        ]
    if not candidates:
        return None, "unmatched_xml"
    candidates.sort(key=lambda item: item[2], reverse=True)
    if len(candidates) > 1 and math.isclose(candidates[0][2], candidates[1][2], abs_tol=1e-9):
        return None, "ambiguous_xml"
    return candidates[0][0], "accepted"


def _local_contrast_and_seam(
    green: np.ndarray,
    component: np.ndarray,
) -> tuple[float, float]:
    binary = (component > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    outer = cv2.dilate(binary, kernel, iterations=3) > 0
    ring = outer & (binary == 0)
    lesion_values = green[binary > 0].astype(np.float32)
    ring_values = green[ring].astype(np.float32)
    contrast = (
        float((ring_values.mean() - lesion_values.mean()) / 255.0)
        if lesion_values.size and ring_values.size
        else float("nan")
    )
    gradient_x = cv2.Sobel(green, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(green, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gradient_x, gradient_y) / 255.0
    boundary = (cv2.dilate(binary, kernel) > 0) & (cv2.erode(binary, kernel) == 0)
    seam = float(np.mean(magnitude[boundary])) if np.any(boundary) else 0.0
    return contrast, seam


class MAPolicy(LesionPolicy):
    lesion_class = "MA"

    def __init__(self, config: MAConfig):
        self.config = config

    def extract_instances(
        self,
        image_id: str,
        split: str,
        image_bgr: np.ndarray,
        lesion_mask: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
        analysis: RetinaAnalysis,
        mask_output_dir: Path,
    ) -> list[dict[str, Any]]:
        if lesion_mask.shape != image_bgr.shape[:2]:
            raise ValueError(f"MA mask/image shape mismatch for {image_id}")
        binary = (lesion_mask > 0).astype(np.uint8)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        rows: list[dict[str, Any]] = []
        mask_output_dir.mkdir(parents=True, exist_ok=True)
        for label in range(1, count):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            component_box = (x, y, x + width, y + height)
            centroid = (float(centroids[label][0]), float(centroids[label][1]))
            matched_index, qc = _match_box(component_box, centroid, boxes)
            clipped = x == 0 or y == 0 or x + width == binary.shape[1] or y + height == binary.shape[0]
            if clipped:
                qc = "clipped"
            component_crop = np.where(labels[y : y + height, x : x + width] == label, 255, 0).astype(np.uint8)
            shape = component_shape(component_crop)
            component_full = np.zeros(binary.shape, dtype=np.uint8)
            component_full[y : y + height, x : x + width] = component_crop
            features = point_features(analysis, *centroid)
            ys, xs = np.nonzero(component_crop)
            analysis_xs = np.clip(
                np.rint((xs + x) * analysis.scale).astype(int), 0, analysis.distance_map.shape[1] - 1
            )
            analysis_ys = np.clip(
                np.rint((ys + y) * analysis.scale).astype(int), 0, analysis.distance_map.shape[0] - 1
            )
            boundary_distance = float(np.min(analysis.distance_map[analysis_ys, analysis_xs]))
            contrast, seam = _local_contrast_and_seam(image_bgr[:, :, 1], component_full)
            instance_id = f"{image_id}_ma_{label:04d}"
            mask_path = mask_output_dir / f"{instance_id}.png"
            if not cv2.imwrite(str(mask_path), component_crop):
                raise IOError(f"failed to write instance mask: {mask_path}")
            xml_box = boxes[matched_index] if matched_index is not None else None
            rows.append(
                {
                    "instance_id": instance_id,
                    "image_id": image_id,
                    "split": split,
                    "lesion_class": self.lesion_class,
                    "component_label": label,
                    "mask_path": str(mask_path.resolve()),
                    "bbox_xmin": x,
                    "bbox_ymin": y,
                    "bbox_xmax": x + width,
                    "bbox_ymax": y + height,
                    "centroid_x": centroid[0],
                    "centroid_y": centroid[1],
                    "area": shape["area"],
                    "area_normalized": shape["area"]
                    / max((2.0 * analysis.fov.radius / analysis.scale) ** 2, 1.0),
                    "perimeter": shape["perimeter"],
                    "circularity": shape["circularity"],
                    "shape_eccentricity": shape["shape_eccentricity"],
                    "xml_box_index": "" if matched_index is None else matched_index,
                    "xml_bbox": "" if xml_box is None else ",".join(map(str, xml_box)),
                    "centroid_vessel_distance": features["distance_px_analysis"],
                    "centroid_vessel_distance_normalized": features["distance_normalized"],
                    "boundary_vessel_distance": boundary_distance,
                    "boundary_vessel_distance_normalized": boundary_distance
                    / max(2.0 * analysis.fov.radius, 1.0),
                    "retinal_eccentricity": features["retinal_eccentricity"],
                    "local_vessel_density": features["local_vessel_density"],
                    "local_luminance": features["local_luminance"],
                    "local_contrast": contrast,
                    "boundary_gradient": seam,
                    "distance_decile": "",
                    "qc_status": qc,
                    "eligible_donor": split == "train" and qc == "accepted",
                }
            )
        return rows

    def transform(
        self,
        image_patch: np.ndarray,
        lesion_mask: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        angle = float(rng.uniform(-self.config.rotation_degrees, self.config.rotation_degrees))
        scale = float(rng.uniform(self.config.scale_min, self.config.scale_max))
        h, w = lesion_mask.shape
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        transformed_image = cv2.warpAffine(
            image_patch,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        transformed_mask = cv2.warpAffine(
            lesion_mask,
            matrix,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        transformed_mask = np.where(transformed_mask > 0, 255, 0).astype(np.uint8)
        if not np.any(transformed_mask):
            raise ValueError("MA transform removed the lesion mask")
        return transformed_image, transformed_mask, {"rotation_degrees": angle, "scale": scale}

    def support_mask(self, lesion_mask: np.ndarray, mode: str) -> np.ndarray:
        binary = np.where(lesion_mask > 0, 255, 0).astype(np.uint8)
        if mode == "exact":
            return binary
        equivalent_radius = math.sqrt(max(np.count_nonzero(binary), 1) / math.pi)
        fraction = 0.25 if mode == "dilate1" else 0.50 if mode == "dilate2" else None
        if fraction is None:
            raise ValueError(f"unknown mask support: {mode}")
        radius = max(1, round(equivalent_radius * fraction))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.dilate(binary, kernel)
