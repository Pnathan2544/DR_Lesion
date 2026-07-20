from pathlib import Path

import cv2
import numpy as np

from dr_synthesis.config import MAConfig
from dr_synthesis.policy import MAPolicy
from dr_synthesis.retina import FOV, RetinaAnalysis, build_distance_map


def fake_analysis(shape: tuple[int, int]) -> RetinaAnalysis:
    h, w = shape
    fov_mask = np.full(shape, 255, dtype=np.uint8)
    vessel = np.zeros(shape, dtype=np.uint8)
    vessel[:, 20] = 255
    green = np.full(shape, 120, dtype=np.uint8)
    return RetinaAnalysis(
        scale=1.0,
        fov=FOV(w / 2, h / 2, min(h, w) / 2, 1.0),
        fov_mask=fov_mask,
        vessel_raw=vessel,
        vessel_clean=vessel,
        distance_map=build_distance_map(vessel),
        optic_disc_mask=np.zeros(shape, dtype=np.uint8),
        optic_disc_confidence=1.0,
        green=green,
    )


def test_ma_extraction_accepts_irregular_component(tmp_path: Path) -> None:
    image = np.full((64, 64, 3), 120, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[30:34, 39:42] = 255
    mask[32, 42] = 255
    image[mask > 0] = (40, 50, 40)
    policy = MAPolicy(MAConfig())
    rows = policy.extract_instances(
        "sample",
        "train",
        image,
        mask,
        [(38, 29, 44, 35)],
        fake_analysis(mask.shape),
        tmp_path,
    )
    assert len(rows) == 1
    assert rows[0]["qc_status"] == "accepted"
    assert rows[0]["eligible_donor"] is True
    assert float(rows[0]["area"]) == 13
    assert Path(rows[0]["mask_path"]).is_file()


def test_transform_is_seed_deterministic() -> None:
    patch = np.full((21, 21, 3), 100, dtype=np.uint8)
    mask = np.zeros((21, 21), dtype=np.uint8)
    cv2.circle(mask, (10, 10), 2, 255, -1)
    policy = MAPolicy(MAConfig())
    left = policy.transform(patch, mask, np.random.default_rng(7))
    right = policy.transform(patch, mask, np.random.default_rng(7))
    assert np.array_equal(left[0], right[0])
    assert np.array_equal(left[1], right[1])
    assert left[2] == right[2]


def test_support_masks_are_monotonic() -> None:
    mask = np.zeros((15, 15), dtype=np.uint8)
    mask[7, 7] = 255
    policy = MAPolicy(MAConfig())
    areas = [np.count_nonzero(policy.support_mask(mask, mode)) for mode in ("exact", "dilate1", "dilate2")]
    assert areas[0] <= areas[1] <= areas[2]

