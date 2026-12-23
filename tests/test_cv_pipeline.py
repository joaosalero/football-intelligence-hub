from __future__ import annotations

import numpy as np

from football_hub.core.hardware import HardwareTier
from football_hub.core.video import (
    ByteTrackLite,
    Detection,
    LocalCVPipeline,
    cluster_jerseys_kmeans,
    compute_homography_dlt,
    project_points_to_pitch,
    reprojection_rmse,
)
from football_hub.products.tactical_video import analyze_cv_tracks


def test_homography_dlt_exact_projection_and_rmse() -> None:
    # Map 4 image corners (1000x500 frame) to FIFA pitch corners (105m x 68m)
    img_pts = [(0.0, 0.0), (1000.0, 0.0), (1000.0, 500.0), (0.0, 500.0)]
    pitch_pts = [(0.0, 0.0), (105.0, 0.0), (105.0, 68.0), (0.0, 68.0)]

    h = compute_homography_dlt(img_pts, pitch_pts)
    assert reprojection_rmse(img_pts, pitch_pts, h) < 1e-6

    center = project_points_to_pitch([(500.0, 250.0)], h)
    assert np.allclose(center[0], [52.5, 34.0], atol=1e-4)


def test_bytetrack_lite_id_persistence_and_low_conf_recovery() -> None:
    tracker = ByteTrackLite(high_thresh=0.5, low_thresh=0.15, iou_thresh=0.25)

    # Frame 0: 2 players with high confidence
    f0 = tracker.update(
        [
            Detection((100, 100, 140, 200), confidence=0.90, jersey_rgb=(220, 20, 20)),
            Detection((500, 120, 540, 220), confidence=0.88, jersey_rgb=(20, 40, 220)),
        ]
    )
    assert [tid for tid, _ in f0] == [1, 2]

    # Frame 1: player 1 slightly moves with low confidence (0.25) -> ByteTrack recovers ID 1!
    f1 = tracker.update(
        [
            Detection((105, 102, 145, 202), confidence=0.25, jersey_rgb=(215, 25, 25)),
            Detection((504, 122, 544, 222), confidence=0.85, jersey_rgb=(22, 42, 218)),
        ]
    )
    assert [tid for tid, _ in f1] == [1, 2]


def test_jersey_clustering_and_end_to_end_cv_to_layer2() -> None:
    labels = cluster_jerseys_kmeans(
        [
            (230.0, 20.0, 20.0),   # red
            (215.0, 30.0, 25.0),   # red
            (240.0, 240.0, 240.0), # white
            (235.0, 238.0, 245.0), # white
        ]
    )
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]

    # Tier 0 gracefully skips heavy CV
    cv_t0 = LocalCVPipeline(tier=HardwareTier.TIER_0)
    res_t0 = cv_t0.process_detection_sequence([{"frame_index": 0, "timestamp_s": 0.0, "detections": []}])
    assert res_t0.mode == "qualitative_frame_sampling"
    assert res_t0.frame_tracks == []

    # Tier 2 runs full tracking + clustering + 2D homography -> feeds Layer 2 deterministic analytics!
    h = compute_homography_dlt(
        [(0.0, 0.0), (1000.0, 0.0), (1000.0, 500.0), (0.0, 500.0)],
        [(0.0, 0.0), (105.0, 0.0), (105.0, 68.0), (0.0, 68.0)],
    )
    cv_t2 = LocalCVPipeline(tier=HardwareTier.TIER_2)
    res_t2 = cv_t2.process_detection_sequence(
        [
            {
                "frame_index": 0,
                "timestamp_s": 0.0,
                "detections": [
                    Detection((700, 150, 740, 250), confidence=0.92, jersey_rgb=(220, 20, 20)),
                    Detection((800, 200, 840, 300), confidence=0.90, jersey_rgb=(210, 25, 25)),
                    Detection((200, 150, 240, 250), confidence=0.91, jersey_rgb=(240, 240, 240)),
                ],
            }
        ],
        homography=h,
    )
    assert res_t2.unique_tracks == 3
    layer2 = analyze_cv_tracks(res_t2.frame_tracks)
    assert layer2["frames_analyzed"] == 1
    assert set(layer2["teams"].keys()) == {"team_a", "team_b"}
