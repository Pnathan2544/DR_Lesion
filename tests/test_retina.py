import cv2
import numpy as np

from dr_synthesis.config import MAConfig
from dr_synthesis.retina import build_distance_map, detect_fov


def test_detect_fov_on_synthetic_fundus() -> None:
    image = np.zeros((256, 300, 3), dtype=np.uint8)
    cv2.circle(image, (150, 128), 110, (30, 90, 120), -1)
    fov, mask = detect_fov(image)
    assert abs(fov.center_x - 150) < 2
    assert abs(fov.center_y - 128) < 2
    assert abs(fov.radius - 110) < 3
    assert mask[128, 150] == 255
    assert fov.confidence > 0.8


def test_distance_map_is_distance_to_vessel() -> None:
    vessel = np.zeros((21, 21), dtype=np.uint8)
    vessel[:, 10] = 255
    distance = build_distance_map(vessel)
    assert distance[10, 10] == 0
    assert 4.8 < distance[10, 15] < 5.2


def test_config_rejects_unknown_modes() -> None:
    config = MAConfig(blend="unknown")
    try:
        config.validate()
    except ValueError as error:
        assert "blend" in str(error)
    else:
        raise AssertionError("invalid blend mode was accepted")

