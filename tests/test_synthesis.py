import numpy as np

from dr_synthesis.synthesis import _lab_context_match, _quality_metrics, _select_candidate


def test_vessel_selection_respects_distance_bin() -> None:
    stats = {
        "distance_edges": [i / 100 for i in range(11)],
        "metrics": {
            "retinal_eccentricity": {"iqr": 0.2},
            "local_vessel_density": {"iqr": 0.1},
            "local_luminance": {"iqr": 0.2},
        },
    }
    donor = {
        "centroid_vessel_distance_normalized": "0.035",
        "retinal_eccentricity": "0.4",
        "local_vessel_density": "0.2",
        "local_luminance": "0.5",
    }
    candidates = [
        {"distance_normalized": 0.08, "retinal_eccentricity": 0.4, "local_vessel_density": 0.2, "local_luminance": 0.5},
        {"distance_normalized": 0.034, "retinal_eccentricity": 0.45, "local_vessel_density": 0.2, "local_luminance": 0.5},
    ]
    selected = _select_candidate(candidates, donor, stats, "contextual")
    assert selected is candidates[1]


def test_context_match_moves_background_toward_target() -> None:
    source = np.full((21, 21, 3), (20, 50, 80), dtype=np.uint8)
    target = np.full((21, 21, 3), (60, 90, 120), dtype=np.uint8)
    support = np.zeros((21, 21), dtype=np.uint8)
    support[9:12, 9:12] = 255
    adjusted = _lab_context_match(source, target, support)
    assert np.linalg.norm(adjusted[0, 0].astype(float) - target[0, 0]) < np.linalg.norm(
        source[0, 0].astype(float) - target[0, 0]
    )


def test_quality_metrics_detect_change() -> None:
    target = np.full((31, 31, 3), 120, dtype=np.uint8)
    result = target.copy()
    lesion = np.zeros((31, 31), dtype=np.uint8)
    lesion[14:17, 14:17] = 255
    result[lesion > 0] = 50
    metrics = _quality_metrics(result, target, lesion, lesion)
    assert metrics["local_contrast"] > 0
    assert metrics["lesion_change"] > 0
    assert metrics["mask_area"] == 9
