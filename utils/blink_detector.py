import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from collections import deque
import config

class BlinkDetector:
    def __init__(self):
        # Blink state tracking
        self.ear_consec_count = 0
        self.total_blinks = 0
        self.blink_timestamps = deque()

        # EAR history for PERCLOS
        self.ear_history = deque(maxlen=config.PERCLOS_WINDOW)

        # Per-frame EAR values for smoothing
        self.ear_history_smooth = deque(maxlen=30)

        # Session timer
        self.frame_count = 0
        self.session_start_time = None

        # State flags
        self.eye_closed = False
        self.last_ear_left = 0.0
        self.last_ear_right = 0.0

    # ─── EAR Calculation ──────────────────────────────────────────

    def calculate_ear(self, eye_points):
        """
        Calculate Eye Aspect Ratio (EAR) for one eye.

        EAR formula from Soukupova & Cech (2016):
            EAR = (vertical_1 + vertical_2) / (2 * horizontal)

        For our 4-point simplified version:
            index 0 = top lid point
            index 1 = bottom lid point
            index 2 = left corner
            index 3 = right corner

        When eye is open:   EAR ≈ 0.25–0.35
        When eye is closed: EAR ≈ 0.0–0.15

        Args:
            eye_points: numpy array of shape (4, 2) in pixel coords

        Returns:
            EAR value (float between 0.0 and 1.0)
        """
        if eye_points is None or len(eye_points) < 4:
            return 0.3

        top    = eye_points[0].astype(float)
        bottom = eye_points[1].astype(float)
        left   = eye_points[2].astype(float)
        right  = eye_points[3].astype(float)

        # Vertical distance — top to bottom lid
        vertical = np.linalg.norm(top - bottom)

        # Horizontal distance — left to right corner
        horizontal = np.linalg.norm(left - right)

        if horizontal == 0:
            return 0.3

        ear = vertical / horizontal
        return float(ear)

    def calculate_average_ear(self, left_eye_points, right_eye_points):
        """
        Calculate average EAR across both eyes.
        Using both eyes makes detection more robust
        against natural asymmetry and head tilt.
        """
        ear_left  = self.calculate_ear(left_eye_points)
        ear_right = self.calculate_ear(right_eye_points)

        self.last_ear_left  = ear_left
        self.last_ear_right = ear_right

        return (ear_left + ear_right) / 2.0

    # ─── Blink Detection ──────────────────────────────────────────

    def detect_blink(self, avg_ear):
        """
        Detect a single blink event using EAR threshold.

        A blink is registered when EAR drops below threshold
        for at least EAR_CONSEC_FRAMES consecutive frames,
        then rises back above threshold.

        This two-stage detection prevents false positives
        from single-frame landmark jitter.

        Args:
            avg_ear: average EAR value this frame

        Returns:
            True if a blink was just completed, False otherwise
        """
        blink_detected = False

        if avg_ear < config.EAR_THRESHOLD:
            self.ear_consec_count += 1
            self.eye_closed = True
        else:
            if self.eye_closed and \
               self.ear_consec_count >= config.EAR_CONSEC_FRAMES:
                self.total_blinks += 1
                self.blink_timestamps.append(self.frame_count)
                blink_detected = True

            self.ear_consec_count = 0
            self.eye_closed = False

        return blink_detected

    # ─── Blink Rate ───────────────────────────────────────────────

    def get_blink_rate(self):
        """
        Calculate blinks per minute over a rolling 60-second window.

        Normal resting blink rate: 15–20 blinks/minute
        Under cognitive load:       8–12 blinks/minute (suppressed)
        Under fatigue/drowsiness:  25–30 blinks/minute (elevated)

        Returns:
            blinks per minute (float)
        """
        # Remove blink timestamps older than 60 seconds worth of frames
        window_frames = config.FPS * 60
        cutoff = self.frame_count - window_frames

        while self.blink_timestamps and \
              self.blink_timestamps[0] < cutoff:
            self.blink_timestamps.popleft()

        # Convert count in window to per-minute rate
        elapsed_frames = min(self.frame_count, window_frames)
        elapsed_minutes = elapsed_frames / (config.FPS * 60)

        if elapsed_minutes < 0.05:
            return 0.0

        return len(self.blink_timestamps) / elapsed_minutes

    # ─── PERCLOS ──────────────────────────────────────────────────

    def calculate_perclos(self, avg_ear):
        """
        Calculate PERCLOS — PERcentage of CLOSure over the eye.

        PERCLOS definition (Wierwille et al., 1994):
          The proportion of time the eye is 80% or more closed
          over a defined time window.

        We approximate 80% closure as EAR < EAR_THRESHOLD * 1.3
        (slightly looser than blink threshold to catch heavy eyelids).

        PERCLOS interpretation:
          < 0.08  — alert
          0.08–0.15 — mild drowsiness
          > 0.15  — significant drowsiness

        Args:
            avg_ear: average EAR this frame

        Returns:
            PERCLOS value 0.0–1.0
        """
        # 80% closure threshold is slightly looser than blink threshold
        closure_threshold = config.EAR_THRESHOLD * 1.3

        # Record whether eye is substantially closed this frame
        is_closed = 1 if avg_ear < closure_threshold else 0
        self.ear_history.append(is_closed)

        if len(self.ear_history) == 0:
            return 0.0

        return float(np.mean(self.ear_history))

    # ─── EAR Smoothing ────────────────────────────────────────────

    def get_smoothed_ear(self, avg_ear):
        """
        Apply rolling average smoothing to EAR signal.
        Reduces jitter in the live display.
        """
        self.ear_history_smooth.append(avg_ear)
        return float(np.mean(self.ear_history_smooth))

    # ─── Main Update ──────────────────────────────────────────────

    def update(self, left_eye_points, right_eye_points):
        """
        Main function — call this every frame.

        Args:
            left_eye_points:  (4, 2) pixel array from EyeExtractor
            right_eye_points: (4, 2) pixel array from EyeExtractor

        Returns:
            dict with keys:
              ear           — raw average EAR this frame
              ear_smooth    — smoothed EAR
              ear_left      — left eye EAR
              ear_right     — right eye EAR
              blink_now     — True if blink just completed
              total_blinks  — total blinks this session
              blink_rate    — blinks per minute (rolling)
              perclos       — PERCLOS value 0.0–1.0
              eye_closed    — True if eye currently closed
        """
        self.frame_count += 1

        # Step 1 — calculate EAR
        avg_ear = self.calculate_average_ear(left_eye_points, right_eye_points)
        ear_smooth = self.get_smoothed_ear(avg_ear)

        # Step 2 — detect blink event
        blink_now = self.detect_blink(avg_ear)

        # Step 3 — calculate rolling blink rate
        blink_rate = self.get_blink_rate()

        # Step 4 — calculate PERCLOS
        perclos = self.calculate_perclos(avg_ear)

        return {
            "ear":          avg_ear,
            "ear_smooth":   ear_smooth,
            "ear_left":     self.last_ear_left,
            "ear_right":    self.last_ear_right,
            "blink_now":    blink_now,
            "total_blinks": self.total_blinks,
            "blink_rate":   blink_rate,
            "perclos":      perclos,
            "eye_closed":   self.eye_closed
        }

    # ─── Reset ────────────────────────────────────────────────────

    def reset(self):
        """Reset all state — starts fresh."""
        self.__init__()
        print("[BlinkDetector] Reset complete.")


if __name__ == "__main__":
    from utils.eye_extractor import EyeExtractor
    import cv2

    extractor = EyeExtractor()
    detector  = BlinkDetector()

    extractor.start_camera()
    print("[Test] Blink detector preview — press Q to quit.")
    print("[Test] Blink normally and watch the counters.")

    while True:
        success, frame = extractor.read_frame()
        if not success:
            break

        landmarks = extractor.extract_landmarks(frame)

        if landmarks is not None:
            pixel_lm = extractor.landmarks_to_pixels(landmarks, frame)

            left_eye  = extractor.get_left_eye_points(pixel_lm)
            right_eye = extractor.get_right_eye_points(pixel_lm)

            result = detector.update(left_eye, right_eye)

            # Choose display color based on eye state
            color = (0, 0, 255) if result["eye_closed"] else (0, 255, 0)

            cv2.putText(frame,
                f"EAR: {result['ear_smooth']:.3f}  "
                f"({'CLOSED' if result['eye_closed'] else 'OPEN'})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            cv2.putText(frame,
                f"Blinks: {result['total_blinks']}   "
                f"Rate: {result['blink_rate']:.1f}/min",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            cv2.putText(frame,
                f"PERCLOS: {result['perclos']:.3f}  "
                f"({'DROWSY' if result['perclos'] > 0.08 else 'Alert'})",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)

            if result["blink_now"]:
                cv2.putText(frame, "BLINK!",
                    (280, 240), cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0, 255, 255), 3)

        else:
            cv2.putText(frame, "No face detected",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2)

        cv2.imshow("GazeSync — Blink Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    extractor.stop_camera()