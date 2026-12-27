import cv2
import numpy as np
import pytest

from src.config import CameraZone
from src.motion import ClipDetection, FrameDetection
from src.scoring import features_from_detection


@pytest.mark.parametrize(
    ("green_subject_frames", "uniform_fraction"),
    [(0, 0.0), (2, 0.0), (4, 1.0)],
)
def test_uniform_colour_requires_repeated_green_on_the_moving_subject(
    green_subject_frames, uniform_fraction
):
    background = np.full((72, 112, 3), 100, dtype=np.uint8)
    green = (60, 100, 65)
    background[:, :32] = green
    background[:, 92:] = (130, 90, 90)
    frames = []
    for index, x in enumerate((13, 37, 58, 79, 96)):
        contour = np.array([[[x, 24]], [[x + 11, 24]], [[x + 11, 54]], [[x, 54]]])
        frame = background.copy()
        if index < green_subject_frames:
            cv2.drawContours(frame, [contour], -1, green, cv2.FILLED)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        frames.append(
            FrameDetection(
                index=index, frame=frame, mask=mask, all_contours=[contour],
                blobs=[contour], largest=contour, centroid=(x + 5.5, 39.0),
                motion_pixel_fraction=0.04, median_grey=100.0, is_flare=False,
            )
        )
    clip = ClipDetection(
        frames=frames, background=cv2.cvtColor(background, cv2.COLOR_BGR2GRAY),
        frame_width=112, frame_height=72, warmup_dropped=0, total_frames=len(frames),
        dropped_frames=[], dropped_frame_boxes=[],
    )
    zone = CameraZone(
        fence=((0.05, 0.0), (0.05, 1.0)), outside="left", depth_cutoff=0.0, ignore=()
    )

    features = features_from_detection(clip, zone, fps=5.0, daylight_hint=True)

    assert features is not None
    assert features["green_uniform_fraction"] == uniform_fraction
    assert features["ambient_colour_diversity"] > 0.03


def _short_clip(positions, *, recovered=False, colour=(60, 100, 65)):
    """One warmup frame followed by a direct box and two more frames."""
    frames = []
    for index, x in enumerate(positions):
        frame = np.full((120, 160, 3), 145, dtype=np.uint8)
        # Green mesh is present even in the absence of a moving subject.
        frame[40:70, 68:73] = (50, 100, 55)
        if x is not None:
            frame[49:55, x:x + 5] = colour
        if index == 0:
            warmup = frame - 25
            continue
        contour = np.array([[[55, 43]], [[65, 43]], [[65, 64]], [[55, 64]]], dtype=np.int32)
        direct = index == 1
        frames.append(FrameDetection(
            index=index - 1, frame=frame, mask=np.zeros(frame.shape[:2], np.uint8),
            all_contours=[contour] if direct else [], blobs=[contour] if direct else [],
            largest=contour if direct else None, centroid=(60, 53) if direct else None,
            recovered=recovered, motion_pixel_fraction=0.01, median_grey=145, is_flare=False,
        ))
    return ClipDetection(
        frames=frames, background=np.full((120, 160), 145, np.uint8),
        frame_width=160, frame_height=120, warmup_dropped=1, total_frames=len(positions),
        dropped_frames=[warmup], dropped_frame_boxes=[None],
    )


@pytest.mark.parametrize(
    ("positions", "recovered", "fence", "expected_pixels"),
    [
        ((51, 58, None, None), False, 0.25, 30),  # crosses the exposure change
        ((51, 58, None, None), True, 0.25, 0),  # no direct box
        ((51, 58, None, None), False, 0.34, 0),  # warmup patch outside
        ((None, 58, None, None), False, 0.25, 0),  # one green flash
        ((58, 58, None, None), False, 0.25, 0),  # no translation
        ((44, 50, None, None), False, 0.25, 0),  # unrelated to the direct box
        ((None, None, None, None), False, 0.25, 0),  # mesh and exposure change only
    ],
)
def test_moving_green_requires_two_inside_positions_near_a_direct_detection(
    positions, recovered, fence, expected_pixels
):
    clip = _short_clip(positions, recovered=recovered)
    zone = CameraZone(
        fence=((fence, 0.0), (fence, 1.0)), outside="left", depth_cutoff=0.0, ignore=()
    )
    features = features_from_detection(clip, zone, fps=5.0, daylight_hint=True)
    assert features["moving_green_area_fraction"] == pytest.approx(expected_pixels / (120 * 160))
    assert features["green_uniform_fraction"] == 0.0


def test_moving_green_excludes_ignored_pixels_and_other_colours():
    for ignore, colour in [
        ((((0.30, 0.35), (0.345, 0.35), (0.345, 0.5), (0.30, 0.5)),), (60, 100, 65)),
        ((), (105, 60, 50)),
    ]:
        zone = CameraZone(
            fence=((0.25, 0.0), (0.25, 1.0)), outside="left", depth_cutoff=0.0, ignore=ignore
        )
        clip = _short_clip((51, 58, None, None), colour=colour)
        features = features_from_detection(clip, zone, fps=5.0, daylight_hint=True)
        assert features["moving_green_area_fraction"] == 0.0
