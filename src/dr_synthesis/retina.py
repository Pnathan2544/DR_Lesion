from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.filters import frangi

from .config import MAConfig


@dataclass(frozen=True)
class FOV:
    center_x: float
    center_y: float
    radius: float
    confidence: float


@dataclass(frozen=True)
class RetinaAnalysis:
    scale: float
    fov: FOV
    fov_mask: np.ndarray
    vessel_raw: np.ndarray
    vessel_clean: np.ndarray
    distance_map: np.ndarray
    optic_disc_mask: np.ndarray
    optic_disc_confidence: float
    green: np.ndarray
    config_signature: str = ""

    def metadata(self) -> dict[str, float | str]:
        return {
            "scale": float(self.scale),
            "fov_center_x": float(self.fov.center_x),
            "fov_center_y": float(self.fov.center_y),
            "fov_radius": float(self.fov.radius),
            "fov_confidence": float(self.fov.confidence),
            "optic_disc_confidence": float(self.optic_disc_confidence),
            "config_signature": self.config_signature,
        }


def analysis_config_signature(config: MAConfig) -> str:
    keys = (
        "analysis_retinal_diameter", "clahe_clip_limit", "clahe_grid_size",
        "frangi_sigma_min", "frangi_sigma_max", "frangi_threshold",
        "vessel_min_component_area", "vessel_min_component_extent",
    )
    payload = {key: getattr(config, key) for key in keys}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def detect_fov(image_bgr: np.ndarray) -> tuple[FOV, np.ndarray]:
    if image_bgr is None or image_bgr.ndim != 3:
        raise ValueError("expected a BGR image")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, threshold = cv2.threshold(blurred, 10, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("no retinal field-of-view contour found")
    contour = max(contours, key=cv2.contourArea)
    (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
    h, w = gray.shape
    if radius < 0.25 * min(h, w):
        raise ValueError("detected field of view is implausibly small")
    circle_area = math.pi * radius * radius
    fill = min(1.0, cv2.contourArea(contour) / max(circle_area, 1.0))
    border_penalty = float(
        center_x - radius < -2
        or center_y - radius < -2
        or center_x + radius > w + 2
        or center_y + radius > h + 2
    )
    confidence = max(0.0, min(1.0, fill - 0.15 * border_penalty))
    if confidence < 0.55:
        raise ValueError(f"low-confidence field of view: {confidence:.3f}")
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (round(center_x), round(center_y)), round(radius), 255, -1)
    return FOV(center_x, center_y, radius, confidence), mask


def apply_clahe(green: np.ndarray, config: MAConfig) -> np.ndarray:
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=(config.clahe_grid_size, config.clahe_grid_size),
    )
    return clahe.apply(green)


def build_vessel_masks(
    green: np.ndarray,
    fov_mask: np.ndarray,
    config: MAConfig,
) -> tuple[np.ndarray, np.ndarray]:
    enhanced = apply_clahe(green, config)
    response = frangi(
        enhanced.astype(np.float32) / 255.0,
        sigmas=range(config.frangi_sigma_min, config.frangi_sigma_max + 1),
        black_ridges=True,
    )
    raw = ((response > config.frangi_threshold) & (fov_mask > 0)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    for label in range(1, count):
        width = stats[label, cv2.CC_STAT_WIDTH]
        height = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]
        if (
            area < config.vessel_min_component_area
            or max(width, height) < config.vessel_min_component_extent
        ):
            clean[labels == label] = 0
    return raw, clean


def build_distance_map(vessel_mask: np.ndarray) -> np.ndarray:
    binary = np.where(vessel_mask > 0, 0, 255).astype(np.uint8)
    return cv2.distanceTransform(binary, cv2.DIST_L2, maskSize=5)


def detect_optic_disc(
    image_bgr: np.ndarray,
    fov_mask: np.ndarray,
    vessel_mask: np.ndarray,
    fov_radius: float,
) -> tuple[np.ndarray, float]:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    light = cv2.GaussianBlur(lab[:, :, 0], (0, 0), max(3.0, fov_radius * 0.015))
    values = light[fov_mask > 0]
    empty = np.zeros(fov_mask.shape, dtype=np.uint8)
    if values.size == 0:
        return empty, 0.0
    threshold = float(np.percentile(values, 98.5))
    bright = np.where((light >= threshold) & (fov_mask > 0), 255, 0).astype(np.uint8)
    size = max(3, 2 * round(fov_radius * 0.015) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)
    candidates: list[tuple[float, int, float]] = []
    fov_diameter = 2.0 * fov_radius
    for label in range(1, count):
        area = float(stats[label, cv2.CC_STAT_AREA])
        equivalent_diameter = 2.0 * math.sqrt(area / math.pi)
        if not (0.03 * fov_diameter <= equivalent_diameter <= 0.20 * fov_diameter):
            continue
        component = labels == label
        dilation_radius = max(2, round(equivalent_diameter))
        dilation_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilation_radius + 1, 2 * dilation_radius + 1)
        )
        neighborhood = cv2.dilate(component.astype(np.uint8), dilation_kernel) > 0
        vessel_density = float(np.mean(vessel_mask[neighborhood] > 0))
        brightness = float(np.mean(light[component]) / 255.0)
        score = brightness + 1.5 * vessel_density
        candidates.append((score, label, equivalent_diameter))
    if not candidates:
        return empty, 0.0
    candidates.sort(reverse=True)
    score, label, equivalent_diameter = candidates[0]
    component = (labels == label).astype(np.uint8) * 255
    radius = max(2, round(equivalent_diameter * 0.75))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    exclusion = cv2.dilate(component, kernel)
    margin = score - candidates[1][0] if len(candidates) > 1 else score
    confidence = float(np.clip(0.5 + margin, 0.0, 1.0))
    return exclusion, confidence


def analyze_retina(image_bgr: np.ndarray, config: MAConfig) -> RetinaAnalysis:
    native_fov, _ = detect_fov(image_bgr)
    scale = config.analysis_retinal_diameter / (2.0 * native_fov.radius)
    h, w = image_bgr.shape[:2]
    analysis_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    analysis_image = cv2.resize(image_bgr, analysis_size, interpolation=cv2.INTER_AREA)
    fov = FOV(
        native_fov.center_x * scale,
        native_fov.center_y * scale,
        native_fov.radius * scale,
        native_fov.confidence,
    )
    fov_mask = np.zeros(analysis_image.shape[:2], dtype=np.uint8)
    cv2.circle(
        fov_mask,
        (round(fov.center_x), round(fov.center_y)),
        round(fov.radius),
        255,
        -1,
    )
    green = analysis_image[:, :, 1]
    raw, clean = build_vessel_masks(green, fov_mask, config)
    distance = build_distance_map(clean)
    disc, disc_confidence = detect_optic_disc(
        analysis_image, fov_mask, clean, fov.radius
    )
    return RetinaAnalysis(
        scale=scale,
        fov=fov,
        fov_mask=fov_mask,
        vessel_raw=raw,
        vessel_clean=clean,
        distance_map=distance,
        optic_disc_mask=disc,
        optic_disc_confidence=disc_confidence,
        green=green,
        config_signature=analysis_config_signature(config),
    )


def save_analysis(path: Path, analysis: RetinaAnalysis) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            metadata=json.dumps(analysis.metadata()),
            fov_mask=analysis.fov_mask,
            vessel_raw=analysis.vessel_raw,
            vessel_clean=analysis.vessel_clean,
            distance_map=analysis.distance_map,
            optic_disc_mask=analysis.optic_disc_mask,
            green=analysis.green,
        )
    temporary.replace(path)


def load_analysis(path: Path) -> RetinaAnalysis:
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        return RetinaAnalysis(
            scale=float(metadata["scale"]),
            fov=FOV(
                float(metadata["fov_center_x"]),
                float(metadata["fov_center_y"]),
                float(metadata["fov_radius"]),
                float(metadata["fov_confidence"]),
            ),
            fov_mask=data["fov_mask"].copy(),
            vessel_raw=data["vessel_raw"].copy(),
            vessel_clean=data["vessel_clean"].copy(),
            distance_map=data["distance_map"].copy(),
            optic_disc_mask=data["optic_disc_mask"].copy(),
            optic_disc_confidence=float(metadata["optic_disc_confidence"]),
            green=data["green"].copy(),
            config_signature=str(metadata.get("config_signature", "")),
        )


def point_features(analysis: RetinaAnalysis, x_native: float, y_native: float) -> dict[str, float]:
    x = int(np.clip(round(x_native * analysis.scale), 0, analysis.green.shape[1] - 1))
    y = int(np.clip(round(y_native * analysis.scale), 0, analysis.green.shape[0] - 1))
    dx = x - analysis.fov.center_x
    dy = y - analysis.fov.center_y
    eccentricity = math.hypot(dx, dy) / max(analysis.fov.radius, 1.0)
    radius = max(2, round(analysis.fov.radius * 0.02))
    y0, y1 = max(0, y - radius), min(analysis.green.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(analysis.green.shape[1], x + radius + 1)
    vessel_density = float(np.mean(analysis.vessel_clean[y0:y1, x0:x1] > 0))
    luminance = float(np.mean(analysis.green[y0:y1, x0:x1]) / 255.0)
    distance = float(analysis.distance_map[y, x])
    return {
        "analysis_x": float(x),
        "analysis_y": float(y),
        "distance_px_analysis": distance,
        "distance_normalized": distance / max(2.0 * analysis.fov.radius, 1.0),
        "retinal_eccentricity": eccentricity,
        "local_vessel_density": vessel_density,
        "local_luminance": luminance,
    }


def component_shape(mask: np.ndarray) -> dict[str, float]:
    binary = (mask > 0).astype(np.uint8)
    area = float(np.count_nonzero(binary))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or area == 0:
        return {"area": area, "perimeter": 0.0, "circularity": 0.0, "shape_eccentricity": 0.0}
    contour = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(contour, True))
    circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter else 0.0
    ys, xs = np.nonzero(binary)
    if len(xs) < 3:
        eccentricity = 0.0
    else:
        covariance = np.cov(np.vstack((xs, ys)))
        eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
        eccentricity = float(
            math.sqrt(max(0.0, 1.0 - eigenvalues[1] / eigenvalues[0]))
        ) if eigenvalues[0] > 0 else 0.0
    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "shape_eccentricity": eccentricity,
    }


def mask_boundary_distance(
    component_mask_native: np.ndarray,
    analysis: RetinaAnalysis,
) -> float:
    resized = cv2.resize(
        component_mask_native.astype(np.uint8),
        (analysis.distance_map.shape[1], analysis.distance_map.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    boundary = (resized > 0) & (cv2.erode(resized, kernel) == 0)
    values = analysis.distance_map[boundary]
    return float(np.min(values)) if values.size else float("nan")
