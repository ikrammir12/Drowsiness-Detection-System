# Defence guide: Simplified geometric head-position measurements; not full 3D pose estimation.
"""Simple head-position detector based on MediaPipe face landmarks.

The detector measures downward head movement and side-to-side head tilt.
It learns a neutral reference during the first 30 frames, so a slightly rotated
camera does not automatically count as a tilted head. No camera calibration,
solvePnP, or 3-axis rotation visualization is required.
"""
from collections import deque
import math
import numpy as np
from config.settings import Settings


# Measures downward head movement and sideways tilt relative to a learned neutral baseline.
class HeadPoseEstimator:
    """Measure downward movement and sideways head tilt relative to baseline."""

    # Initialize this component's state and settings.
    def __init__(self):
        self._baseline_samples = []
        self._roll_baseline_samples = []
        self._history = deque(maxlen=5)
        self._roll_history = deque(maxlen=5)
        self.pitch = 0.0  # Downward movement score, not degrees
        self.yaw = 0.0   # Not used by this simplified method
        self.roll = 0.0  # Side-tilt angle relative to the neutral baseline (degrees)
        self.pose_valid = False
        self._baseline = None
        self._roll_baseline = None

    # Explain the purpose of `_eye_line_angle` in this module.
    @staticmethod
    def _eye_line_angle(left_eye, right_eye) -> float:
        """Return the angle of the eye line in image coordinates, in degrees."""
        dx = float(right_eye.x - left_eye.x)
        dy = float(right_eye.y - left_eye.y)
        if abs(dx) < 1e-6:
            return 0.0
        return math.degrees(math.atan2(dy, dx))

    # Explain the purpose of `_angle_difference` in this module.
    @staticmethod
    def _angle_difference(angle: float, baseline: float) -> float:
        """Smallest signed difference between two angles."""
        return (angle - baseline + 180.0) % 360.0 - 180.0

    # Measure downward head movement and sideways tilt from facial landmarks.
    # Learn a neutral reference first, then measure changes from that reference.
    def estimate(self, landmarks, frame_w: int, frame_h: int):
        points = landmarks.landmark

        # Eye midpoint, nose tip and chin provide a simple downward-movement score.
        eye_y = (points[33].y + points[263].y) / 2.0
        nose_y = points[1].y
        chin_y = points[152].y
        face_height = max(chin_y - eye_y, 0.01)
        nose_ratio = (nose_y - eye_y) / face_height

        # The line joining the outer eye corners detects left/right head tilt.
        eye_line_angle = self._eye_line_angle(points[33], points[263])

        # Collect initial neutral-position samples before judging head movement.
        if self._baseline is None:
            self._baseline_samples.append(nose_ratio)
            self._roll_baseline_samples.append(eye_line_angle)
            if len(self._baseline_samples) >= 30:
                self._baseline = float(np.median(self._baseline_samples))
                self._roll_baseline = float(np.median(self._roll_baseline_samples))
            self.pitch = 0.0
            self.roll = 0.0
        else:
            # Positive score means the nose moved down relative to the face.
            # Convert the downward change into a simple score; this is not degrees.
            score = max(0.0, (nose_ratio - self._baseline) * 100.0)
            self._history.append(score)
            self.pitch = round(float(np.mean(self._history)), 1)

            # Compare current sideways tilt with the learned neutral angle.
            roll_delta = self._angle_difference(eye_line_angle, self._roll_baseline)
            self._roll_history.append(roll_delta)
            self.roll = round(float(np.mean(self._roll_history)), 1)

        self.yaw = 0.0
        self.pose_valid = self._baseline is not None and self._roll_baseline is not None
        return self.pitch, self.yaw, self.roll

    # Check whether the head-position measurements exceed their thresholds.
    # A sustained downward movement or sideways tilt can count as abnormal head position.
    def is_drowsy_pose(self) -> bool:
        """True for sustained downward movement OR sustained side tilt threshold.

        Frame persistence is handled by DrowsinessDetector, preventing a single
        noisy landmark frame from triggering an alert.
        """
        if not self.pose_valid:
            return False
        down = self.pitch >= Settings.HEAD_PITCH_THRESHOLD
        tilted = abs(self.roll) >= Settings.HEAD_ROLL_THRESHOLD
        return down or tilted

    # Return the short head-position status shown on the dashboard.
    def get_status_text(self) -> str:
        if not self.pose_valid:
            return "Learning baseline"
        if self.pitch >= Settings.HEAD_PITCH_THRESHOLD:
            return "HEAD DOWN !"
        if abs(self.roll) >= Settings.HEAD_ROLL_THRESHOLD:
            return "HEAD TILTED !"
        return "Normal"

    # Compatibility method; the simplified detector does not draw 3D axes.
    def draw_axes(self, *args, **kwargs):
        # Kept as a no-op for compatibility with the existing detector.
        return None

    # Clear stored measurements so detection can start fresh.
    def reset(self):
        self._baseline_samples.clear()
        self._roll_baseline_samples.clear()
        self._history.clear()
        self._roll_history.clear()
        self._baseline = None
        self._roll_baseline = None
        self.pitch = self.yaw = self.roll = 0.0
        self.pose_valid = False
