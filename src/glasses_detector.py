# Defence guide: Manual Glasses Mode state controlled by the G key.
"""Manual glasses-mode switch.

Glasses cannot be reliably identified from EAR stability alone, so the driver
activates this mode explicitly with the G key. In glasses mode, eye-based
alerts are ignored and the simplified head-position signal is used instead.
"""


# Stores the manual Glasses Mode state; it does not automatically recognize glasses.
# Despite the class name, this is a manual mode switch, not automatic glasses recognition.
class GlassesDetector:
    # Initialize this component's state and settings.
    def __init__(self):
        self.glasses_detected = False

    # Update the yawn or glasses-mode state using the latest measurement or key action.
    def update(self, avg_ear=None, pitch=None):
        return self.glasses_detected

    # Return the EAR threshold adjusted by this mode's current state.
    @property
    def adjusted_ear_threshold(self):
        return 0.0 if self.glasses_detected else 0.21

    # Switch Glasses Mode on or off.
    # The G key toggles Glasses Mode on or off.
    def toggle(self):
        self.glasses_detected = not self.glasses_detected
        return self.glasses_detected

    # Clear stored measurements so detection can start fresh.
    def reset(self):
        self.glasses_detected = False
