# Defence guide: Automated tests for neutral head position and left/right tilt.
"""Unit tests for the simplified head-position detector."""
from types import SimpleNamespace
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import Settings
from src.head_pose import HeadPoseEstimator


# Build sample facial landmarks for head-position tests.
def make_landmarks(roll_degrees=0.0, nose_ratio=0.5):
    # Synthetic, normalized eye points. Keep their horizontal span fixed and
    # set the right eye's y position to produce the requested line angle.
    left_x, right_x = 0.30, 0.70
    left_y = 0.30
    right_y = left_y + math.tan(math.radians(roll_degrees)) * (right_x - left_x)
    eye_mid_y = (left_y + right_y) / 2
    face_height = 0.40
    nose_y = eye_mid_y + nose_ratio * face_height
    chin_y = eye_mid_y + face_height
    points = [SimpleNamespace(x=0.5, y=eye_mid_y) for _ in range(468)]
    points[33] = SimpleNamespace(x=left_x, y=left_y)
    points[263] = SimpleNamespace(x=right_x, y=right_y)
    points[1] = SimpleNamespace(x=0.5, y=nose_y)
    points[152] = SimpleNamespace(x=0.5, y=chin_y)
    return SimpleNamespace(landmark=points)


# Feed neutral sample landmarks until the baseline is learned.
def learn_neutral(estimator):
    for _ in range(30):
        estimator.estimate(make_landmarks(roll_degrees=0), 640, 480)


# Check that a neutral head position does not trigger a drowsiness pose.
def test_neutral_head_is_not_drowsy_pose():
    estimator = HeadPoseEstimator()
    learn_neutral(estimator)
    estimator.estimate(make_landmarks(roll_degrees=0), 640, 480)
    assert estimator.pose_valid
    assert not estimator.is_drowsy_pose()


# Check that tilt in either direction is detected.
# This test verifies that tilt to either side is detected.
def test_left_and_right_tilt_are_both_detected():
    estimator = HeadPoseEstimator()
    learn_neutral(estimator)
    estimator.estimate(make_landmarks(roll_degrees=25), 640, 480)
    assert estimator.roll > Settings.HEAD_ROLL_THRESHOLD
    assert estimator.is_drowsy_pose()

    estimator.reset()
    learn_neutral(estimator)
    estimator.estimate(make_landmarks(roll_degrees=-25), 640, 480)
    assert estimator.roll < -Settings.HEAD_ROLL_THRESHOLD
    assert estimator.is_drowsy_pose()


# Check that a small tilt stays below the alert threshold.
def test_small_head_tilt_does_not_trigger():
    estimator = HeadPoseEstimator()
    learn_neutral(estimator)
    estimator.estimate(make_landmarks(roll_degrees=8), 640, 480)
    assert not estimator.is_drowsy_pose()
