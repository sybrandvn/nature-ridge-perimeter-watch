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
