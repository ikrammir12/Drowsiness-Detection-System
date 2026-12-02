# Defence guide: Main pipeline: capture a frame, analyze landmarks, decide whether to alert, and update the display.
"""
src/detector.py
───────────────
Core drowsiness detection engine — v2.0

Features:
  1. Eye closure detection using Eye Aspect Ratio (EAR)
  2. Yawn detection using Mouth Aspect Ratio (MAR)
  3. Simple head-down and left/right head-tilt monitoring
  4. Manual Glasses Mode (press G)

Detection logic:
  Normal mode: EAR closure + head position
  Glasses mode: head position (eye-closure alerts are disabled)

A head-position alert requires the downward score or side-tilt angle to remain
above its threshold for several consecutive frames, reducing transient alerts.
"""

import cv2
import numpy as np
import os
import time
from datetime import datetime

# ── MediaPipe FaceMesh API ────────────────────────────────────────
try:
    import mediapipe as mp
    FaceMesh = mp.solutions.face_mesh.FaceMesh
except (AttributeError, ImportError, ModuleNotFoundError) as exc:
    raise ImportError(
        "This project requires the legacy MediaPipe FaceMesh API.\n"
        "From the project's activated virtual environment, run:\n"
        "  python -m pip uninstall -y mediapipe opencv-python opencv-contrib-python\n"
        "  python -m pip install -r requirements.txt\n"
        "Then verify with:\n"
        "  python -c \"import mediapipe as mp; print(mp.__version__); print(mp.solutions.face_mesh)\""
    ) from exc
# ─────────────────────────────────────────────────────────────────

from config.settings import Settings
from src.ear_calculator import (
    compute_ear, average_ear, extract_eye_coords,
    get_eye_outline_coords, EARSmoother
)
from src.yawn_detector import (
    YawnDetector, compute_mar, extract_mouth_coords, get_mouth_outline_coords
)
from src.head_pose import HeadPoseEstimator
from src.glasses_detector import GlassesDetector
from src.alert_manager import AlertManager
from src.display import DisplayRenderer
from src.logger import SessionLogger


# Coordinates the webcam, facial measurements, decision logic, display, alerts, and logging.
class DrowsinessDetector:

    # Initialize this component's state and settings.
    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index

        # Load MediaPipe's pretrained facial-landmark model; this project does not train it.
        self.face_mesh = FaceMesh(
            max_num_faces=1,
            refine_landmarks=Settings.REFINE_LANDMARKS,
            min_detection_confidence=Settings.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=Settings.MIN_TRACKING_CONFIDENCE,
        )

        self.alert_manager  = AlertManager()
        self.smoother       = EARSmoother(window_size=5)
        self.yawn_detector  = YawnDetector()
        self.head_pose      = HeadPoseEstimator()
        self.glasses        = GlassesDetector()
        self.logger         = SessionLogger()

        self.consec_frames  = 0
        self.alert_active   = False
        self.pose_consec    = 0
        self.pose_alert     = False
        self.frame_counter  = 0
        self.total_alerts   = 0
        self.current_fps    = 0.0
        self._fps_counter   = 0
        self._fps_timer     = time.time()
        self.renderer       = None

        print("  [Detector] v2.0 — EAR + Yawn + Head Pose + Glasses")
        print(f"  [Detector] EAR threshold   = {Settings.EAR_THRESHOLD}")
        print(f"  [Detector] MAR threshold   = {Settings.MAR_THRESHOLD}")
        print(f"  [Detector] Down-score threshold = {Settings.HEAD_PITCH_THRESHOLD}")
        print(f"  [Detector] Side-tilt threshold = {Settings.HEAD_ROLL_THRESHOLD}°")

    # Run the live detection loop until the user exits.
    def run(self):
        cap = self._open_camera()
        if cap is None:
            return

        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.renderer = DisplayRenderer(fw, fh)

        print(f"\n  [Detector] Camera opened: {fw}x{fh}")
        print("  [Detector] Detection loop running...\n")
        os.makedirs(Settings.SCREENSHOT_DIR, exist_ok=True)

        try:
            while True:
                # Read the next webcam frame.
                ret, frame = cap.read()
                if not ret:
                    print("  [Detector] Frame read failed.")
                    break

                self.frame_counter += 1
                self._update_fps()

                r = self._analyse_frame(frame)
                self._update_state(r)

                display_frame = self.renderer.render(
                    frame=frame,
                    left_ear=r["left_ear"],
                    right_ear=r["right_ear"],
                    avg_ear=r["avg_ear"],
                    frame_counter=self.frame_counter,
                    consec_frames=self.consec_frames,
                    alert_active=self.alert_active,
                    vibration_active=self.alert_manager.is_vibrating,
                    vibration_intensity=self.alert_manager.vibration_intensity,
                    vibration_phase=self.alert_manager.vibration_phase,
                    fps=self.current_fps,
                    face_detected=r["face_detected"],
                    total_alerts=self.total_alerts,
                    mar=r["mar"],
                    yawn_active=r["yawn_active"],
                    total_yawns=self.yawn_detector.total_yawns,
                    pitch=r["pitch"],
                    yaw=r["yaw"],
                    roll=r["roll"],
                    pose_alert=self.pose_alert,
                    glasses_detected=self.glasses.glasses_detected,
                )

                cv2.imshow(Settings.WINDOW_TITLE, display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                elif key == ord('r'):
                    self._reset_state()
                elif key == ord('s'):
                    self._save_screenshot(display_frame)
                elif key == ord('g'):
                    active = self.glasses.toggle()
                    self.consec_frames = self.pose_consec = 0
                    self.alert_active = self.pose_alert = False
                    self.alert_manager.clear_alert()
                    print("  [Mode] GLASSES MODE ACTIVE — head position only" if active
                          else "  [Mode] NORMAL MODE ACTIVE — eye monitoring restored")

        except KeyboardInterrupt:
            print("\n  [Detector] Interrupted")
        finally:
            self._cleanup(cap)

    # Process one frame and return the face measurements used by the decision logic.
    def _analyse_frame(self, frame: np.ndarray) -> dict:
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        # Ask MediaPipe for facial landmarks in this frame.
        results = self.face_mesh.process(rgb)
        rgb.flags.writeable = True

        empty = {"face_detected": False,
                 "left_ear": 0.0, "right_ear": 0.0, "avg_ear": 0.0,
                 "mar": 0.0, "yawn_active": False,
                 "pitch": 0.0, "yaw": 0.0, "roll": 0.0}

        if not results.multi_face_landmarks:
            return empty

        lms = results.multi_face_landmarks[0]

        # EAR estimates eye opening; lower values generally mean more closed eyes.
        # EAR
        left_ear  = compute_ear(extract_eye_coords(lms, Settings.LEFT_EYE_INDICES,  w, h))
        right_ear = compute_ear(extract_eye_coords(lms, Settings.RIGHT_EYE_INDICES, w, h))
        avg_ear   = self.smoother.smooth(average_ear(left_ear, right_ear))

        ear_color = Settings.COLOR_OK if avg_ear >= Settings.EAR_THRESHOLD else Settings.COLOR_ALERT
        cv2.polylines(frame, [get_eye_outline_coords(lms, Settings.LEFT_EYE_OUTLINE, w, h)],  True, ear_color, 1, cv2.LINE_AA)
        cv2.polylines(frame, [get_eye_outline_coords(lms, Settings.RIGHT_EYE_OUTLINE, w, h)], True, ear_color, 1, cv2.LINE_AA)

        # Estimate downward movement and sideways tilt from the face landmarks.
        # Head pose
        pitch, yaw, roll = self.head_pose.estimate(lms, w, h)
        if Settings.SHOW_HEAD_AXES:
            self.head_pose.draw_axes(frame, lms, w, h)

        # Glasses mode is switched manually with G; automatic glasses guessing
        # from EAR values is unreliable and caused confusing mode changes.

        # MAR estimates how widely the mouth is open.
        # Yawn
        mar = compute_mar(extract_mouth_coords(lms, w, h))
        yawn_active = self.yawn_detector.update(mar)
        mouth_color = Settings.COLOR_ALERT if yawn_active else (0, 200, 100)
        cv2.polylines(frame, [get_mouth_outline_coords(lms, w, h)], True, mouth_color, 1, cv2.LINE_AA)

        return {"face_detected": True,
                "left_ear": left_ear, "right_ear": right_ear, "avg_ear": avg_ear,
                "mar": mar, "yawn_active": yawn_active,
                "pitch": pitch, "yaw": yaw, "roll": roll}

    # Apply thresholds and consecutive-frame counters to decide whether to alert.
    def _update_state(self, r: dict):
        if not r["face_detected"]:
            return

        avg_ear = r["avg_ear"]
        pitch   = r["pitch"]
        yawn    = r["yawn_active"]
        glasses = self.glasses.glasses_detected

        # Choose which alert signals are active in the current mode.
        # Normal mode uses eye closure. Glasses mode uses head position only.
        if not glasses and avg_ear < Settings.EAR_THRESHOLD:
            self.consec_frames += 1
        else:
            self.consec_frames = 0

        if self.head_pose.is_drowsy_pose():
            self.pose_consec += 1
        else:
            self.pose_consec = 0

        # An eye alert requires the EAR condition to persist for the configured number of frames.
        ear_triggered = (not glasses and
                         self.consec_frames >= Settings.CONSEC_FRAMES)
        # A head-position alert requires abnormal pose for the configured number of frames.
        pose_triggered = (self.pose_consec >= Settings.HEAD_POSE_CONSEC_FRAMES)
        yawn_plus_ear = False
        # Combine the applicable alert conditions for normal or Glasses Mode.
        should_alert = pose_triggered if glasses else (ear_triggered or pose_triggered)

        if should_alert:
            if not self.alert_active:
                self.alert_active = True
                self.total_alerts += 1
                parts = []
                if ear_triggered:  parts.append(f"EAR={avg_ear:.3f}")
                if pose_triggered: parts.append(f"DownScore={pitch:.1f}")
                if pose_triggered and abs(r["roll"]) >= Settings.HEAD_ROLL_THRESHOLD:
                    parts.append(f"Tilt={r['roll']:.1f}deg")
                if yawn_plus_ear:  parts.append("Yawn+EAR")
                if glasses:        parts.append("[GLASSES MODE]")
                print(f"\n  [Alert #{self.total_alerts}] DROWSINESS | {' | '.join(parts)}")
            self.alert_manager.trigger_alert(self.frame_counter)
            self.logger.log_event(self.frame_counter, r["left_ear"], r["right_ear"],
                                  avg_ear, self.consec_frames, True,
                                  self.alert_manager.is_vibrating)
        else:
            if self.alert_active:
                print(f"  [Recovery] EAR={avg_ear:.3f} DownScore={pitch:.1f} Tilt={r['roll']:.1f}deg")
            self.alert_active = False
            self.alert_manager.clear_alert()

        self.pose_alert = pose_triggered

    # Reset counters and detector history to their starting state.
    def _reset_state(self):
        self.consec_frames = self.pose_consec = 0
        self.alert_active = self.pose_alert = False
        self.alert_manager.clear_alert()
        self.smoother.reset()
        self.yawn_detector.reset()
        self.head_pose.reset()

    # Open the selected webcam and request the configured frame size and FPS.
    # Open the selected camera and request the configured resolution and frame rate.
    def _open_camera(self):
        print(f"  [Detector] Opening camera {self.camera_index}...")
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"\n  ERROR: Could not open camera {self.camera_index}")
            print("    Try: python main.py --demo")
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  Settings.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Settings.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          Settings.TARGET_FPS)
        return cap

    # Estimate the actual processing frame rate.
    def _update_fps(self):
        self._fps_counter += 1
        if self._fps_counter >= 30:
            now = time.time()
            self.current_fps  = self._fps_counter / (now - self._fps_timer)
            self._fps_timer   = now
            self._fps_counter = 0

    # Save the current frame as a timestamped screenshot.
    def _save_screenshot(self, frame):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(Settings.SCREENSHOT_DIR, f"screenshot_{ts}.png")
        cv2.imwrite(path, frame)
        print(f"  [Screenshot] {path}")

    # Release the camera, windows, model, audio, and logger.
    def _cleanup(self, cap):
        cap.release()
        cv2.destroyAllWindows()
        self.face_mesh.close()
        self.alert_manager.cleanup()
        self.logger.close()
        print("  [Detector] Session ended.")
