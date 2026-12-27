import json
from pathlib import Path

import pytest

from src import db
from src.clip_analysis import analyze_clip
from src.config import Camera, CameraZone, load_thresholds_config


def test_analyze_clip_threads_timestamp_and_classifies(tmp_path: Path):
    conn = db.connect(tmp_path / "test.db")
    camera = Camera(
        id="cam01",
        aliases=(),
        order=0,
        zone=CameraZone(fence=None, outside=None, depth_cutoff=0.0, ignore=()),
        threshold_overrides={},
    )
    seen = {}

    def extract(path, zone, **kwargs):
        seen.update(kwargs)
        return {"green_light_ratio": 0.2, "green_light_flicker": 0.0}

    result = analyze_clip(
        conn=conn,
        channel_id="source",
        message_id=1,
        video_path="clip.mp4",
        timestamp="2026-01-01T20:00:00Z",
        camera=camera,
        thresholds=load_thresholds_config("config/thresholds.yaml"),
        extract_fn=extract,
        use_cache=False,
    )
    assert seen["daylight_hint"] is False
    assert result.features["is_daylight"] == 0.0
    assert result.classification.category == "guard_candidate"
    conn.close()


def test_analyze_clip_applies_cam15_rule_through_production_entry_point():
    from src.config import load_cameras_config

    path = Path(__file__).parents[1] / "fixtures/environment_hypothesis.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    row = next(row for row in rows if row["message_id"] == 24395)

    result = analyze_clip(
        conn=None, channel_id=row["channel_id"], message_id=row["message_id"],
        video_path="clip.mp4", timestamp=row["timestamp"],
        camera=load_cameras_config("config/cameras.yaml").by_id("cam15"),
        thresholds=load_thresholds_config("config/thresholds.yaml"),
        extract_fn=lambda *_args, **_kwargs: dict(row["features"]), use_cache=False,
    )

    assert result.classification.category == "environment_candidate"
    assert result.classification.reason == "cam15_mixed_environment"


@pytest.mark.parametrize(
    "timestamp,colour_diversity,uniform_fraction,distance,pixels,category,reason",
    [
        (
            "2026-12-10T17:10:00Z", 0.05, 0.0, 0.15, 50,
            "resident_candidate", "inside_only_dusk",
        ),
        (
            "2026-12-10T17:10:00Z", 0.01, 0.0, 0.15, 50,
            "guard_candidate", "inside_only_night",
        ),
        (
            "2026-12-10T17:10:00Z", 0.05, 0.5, 0.15, 0,
            "guard_candidate", "inside_only_green_uniform",
        ),
        (
            "2026-12-10T03:15:00Z", 0.05, 0.5, 0.15, 0,
            "guard_candidate", "inside_only_green_uniform",
        ),
        (
            "2026-12-10T19:00:00Z", 0.05, 0.0, 0.15, 0,
            "guard_candidate", "inside_only_night",
        ),
        # Rounded readings from the short dawn patrol and afternoon resident replays.
        pytest.param(
            "2026-12-27T03:20:22Z", 0.006, 0.0, 0.144, 35,
            "guard_candidate", "inside_only_dawn_patrol", id="cam03-26941",
        ),
        pytest.param(
            "2026-12-27T16:50:39Z", 0.047, 0.0, 0.641, 41,
            "resident_candidate", "inside_only_daylight", id="cam01b-26947",
        ),
    ],
)
def test_inside_tagging_with_clip_light_context(
    timestamp, colour_diversity, uniform_fraction, distance, pixels, category, reason
):
    camera = Camera(
        id="cam01",
        aliases=(),
        order=0,
        zone=CameraZone(fence=None, outside=None, depth_cutoff=0.0, ignore=()),
        threshold_overrides={},
    )

    def extract(*_args, **_kwargs):
        return {
            "green_light_ratio": 0.0,
            "green_light_flicker": 0.0,
            "blob_count": 1.0,
            "outside_pixel_fraction": 0.0,
            "zone_classifiable_fraction": 1.0,
            "median_fence_distance": distance,
            "outside_frame_fraction": 0.0,
            "fence_crossed": 0.0,
            "jitter": 0.0,
            "solidity": 1.0,
            "ambient_colour_diversity": colour_diversity,
            "green_uniform_fraction": uniform_fraction,
            "moving_green_area_fraction": pixels / (320 * 240),
        }

    result = analyze_clip(
        conn=None, channel_id="source", message_id=1, video_path="clip.mp4",
        timestamp=timestamp, camera=camera,
        thresholds=load_thresholds_config("config/thresholds.yaml"),
        extract_fn=extract, use_cache=False,
    )

    assert result.classification.category == category
    assert result.classification.reason == reason
