import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.signal import butter, filtfilt
import config

class PupilEstimator:
    def __init__(self):
        self.baseline_left = []
        self.baseline_right = []
        self.baseline_established = False

        self.baseline_mean_left = None
        self.baseline_mean_right = None

        self.pupil_history_left = []
        self.pupil_history_right = []

        self.smoothed_left = []
        self.smoothed_right = []

        self.frame_count = 0

        # Butterworth low-pass filter coefficients
        self.b, self.a = butter(
            config.BUTTERWORTH_ORDER,
            config.BUTTERWORTH_CUTOFF,
            btype='low',
            analog=False
        )

    # ─── Diameter Estimation ──────────────────────────────────────

    def estimate_diameter(self, iris_points):
        """
        Estimate iris/pupil diameter from 4 iris landmark points.

        MediaPipe gives us 4 points around the iris edge:
          index 0 — rightmost point
          index 1 — bottommost point
          index 2 — leftmost point
          index 3 — topmost point

        We compute both horizontal and vertical diameters
        and return their average for robustness.

        Args:
            iris_points: numpy array of shape (4, 2) in pixel coordinates

        Returns:
            diameter in pixels (float)
        """
        if iris_points is None or len(iris_points) < 4:
            return None

        # Horizontal diameter — distance between leftmost and rightmost points
        horizontal = np.linalg.norm(
            iris_points[0].astype(float) - iris_points[2].astype(float)
        )

        # Vertical diameter — distance between topmost and bottommost points
        vertical = np.linalg.norm(
            iris_points[1].astype(float) - iris_points[3].astype(float)
        )

        # Average for robustness against head tilt
        diameter = (horizontal + vertical) / 2.0
        return diameter

    # ─── Baseline Calibration ─────────────────────────────────────

    def update_baseline(self, diameter_left, diameter_right):
        """
        Collect pupil diameter samples during the first BASELINE_FRAMES
        frames to establish a personal resting baseline.

        This makes the system subject-independent — we measure relative
        change from each person's own resting pupil size, not an
        absolute value.
        """
        if self.baseline_established:
            return

        if diameter_left is not None:
            self.baseline_left.append(diameter_left)
        if diameter_right is not None:
            self.baseline_right.append(diameter_right)

        if len(self.baseline_left) >= config.BASELINE_FRAMES and \
           len(self.baseline_right) >= config.BASELINE_FRAMES:

            self.baseline_mean_left = np.mean(self.baseline_left)
            self.baseline_mean_right = np.mean(self.baseline_right)
            self.baseline_established = True

            print(f"[PupilEstimator] Baseline established:")
            print(f"  Left pupil:  {self.baseline_mean_left:.2f}px")
            print(f"  Right pupil: {self.baseline_mean_right:.2f}px")

    def is_baseline_ready(self):
        """Return True once baseline calibration is complete."""
        return self.baseline_established

    def get_baseline_progress(self):
        """Return calibration progress as percentage (0–100)."""
        if self.baseline_established:
            return 100
        progress = len(self.baseline_left) / config.BASELINE_FRAMES * 100
        return min(int(progress), 99)

    # ─── Normalisation ────────────────────────────────────────────

    def normalize_diameter(self, diameter, baseline_mean):
        """
        Convert raw pixel diameter to a normalised relative change value.

        Formula: (current - baseline) / baseline
        Result:  0.0 = at baseline
                 0.1 = 10% larger than baseline (cognitive load increasing)
                -0.1 = 10% smaller than baseline

        Args:
            diameter: current raw diameter in pixels
            baseline_mean: personal baseline mean diameter

        Returns:
            normalised relative change (float)
        """
        if diameter is None or baseline_mean is None or baseline_mean == 0:
            return 0.0
        return (diameter - baseline_mean) / baseline_mean

    # ─── Signal Smoothing ─────────────────────────────────────────

    def smooth_signal(self, signal_history):
        """
        Apply Butterworth low-pass filter to remove noise from pupil signal.

        Raw pupil measurements are noisy due to:
        - Sub-pixel landmark jitter from MediaPipe
        - Micro head movements
        - Lighting fluctuations

        The Butterworth filter preserves the slow cognitive load signal
        while removing high-frequency noise.

        Args:
            signal_history: list of recent diameter values

        Returns:
            smoothed value (float) or last raw value if not enough data
        """
        if len(signal_history) < 15:
            return signal_history[-1] if signal_history else 0.0

        signal_array = np.array(signal_history[-60:], dtype=np.float32)

        try:
            smoothed = filtfilt(self.b, self.a, signal_array)
            return float(smoothed[-1])
        except Exception:
            # Fall back to simple rolling average if filter fails
            return float(np.mean(signal_history[-config.SMOOTHING_WINDOW:]))

    # ─── Rolling Average ──────────────────────────────────────────

    def rolling_average(self, history, window=None):
        """Simple rolling average over the last N frames."""
        if window is None:
            window = config.SMOOTHING_WINDOW
        if not history:
            return 0.0
        recent = history[-window:]
        return float(np.mean(recent))

    # ─── Main Update ──────────────────────────────────────────────

    def update(self, left_iris_points, right_iris_points):
        """
        Main function — call this every frame.

        Takes raw iris landmark points, computes diameters,
        updates baseline, smooths signals, and returns
        normalised pupil dilation values.

        Args:
            left_iris_points:  (4, 2) pixel array from EyeExtractor
            right_iris_points: (4, 2) pixel array from EyeExtractor

        Returns:
            dict with keys:
              raw_left       — raw pixel diameter, left eye
              raw_right      — raw pixel diameter, right eye
              norm_left      — normalised relative change, left
              norm_right     — normalised relative change, right
              smooth_left    — smoothed normalised value, left
              smooth_right   — smoothed normalised value, right
              combined       — average of both eyes (main feature)
              baseline_ready — bool, True once calibration done
              baseline_pct   — calibration progress 0–100
        """
        self.frame_count += 1

        # Step 1 — estimate raw diameters
        raw_left = self.estimate_diameter(left_iris_points)
        raw_right = self.estimate_diameter(right_iris_points)

        # Step 2 — update baseline during calibration period
        self.update_baseline(raw_left, raw_right)

        # Step 3 — normalise relative to personal baseline
        norm_left = self.normalize_diameter(raw_left, self.baseline_mean_left)
        norm_right = self.normalize_diameter(raw_right, self.baseline_mean_right)

        # Step 4 — store in history for smoothing
        if raw_left is not None:
            self.pupil_history_left.append(norm_left)
        if raw_right is not None:
            self.pupil_history_right.append(norm_right)

        # Keep history bounded to avoid memory growth
        max_history = 300
        if len(self.pupil_history_left) > max_history:
            self.pupil_history_left = self.pupil_history_left[-max_history:]
        if len(self.pupil_history_right) > max_history:
            self.pupil_history_right = self.pupil_history_right[-max_history:]

        # Step 5 — smooth the signals
        smooth_left = self.smooth_signal(self.pupil_history_left)
        smooth_right = self.smooth_signal(self.pupil_history_right)

        # Step 6 — combine both eyes into one feature
        combined = (smooth_left + smooth_right) / 2.0

        return {
            "raw_left": raw_left,
            "raw_right": raw_right,
            "norm_left": norm_left,
            "norm_right": norm_right,
            "smooth_left": smooth_left,
            "smooth_right": smooth_right,
            "combined": combined,
            "baseline_ready": self.baseline_established,
            "baseline_pct": self.get_baseline_progress()
        }

    # ─── Reset ────────────────────────────────────────────────────

    def reset(self):
        """Reset all history and baseline — starts fresh."""
        self.__init__()
        print("[PupilEstimator] Reset complete.")


if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from utils.eye_extractor import EyeExtractor
    import cv2

    extractor = EyeExtractor()
    estimator = PupilEstimator()

    extractor.start_camera()
    print("[Test] Running pupil estimator preview — press Q to quit.")
    print("[Test] Please look at the camera. Calibrating baseline...")

    while True:
        success, frame = extractor.read_frame()
        if not success:
            break

        landmarks = extractor.extract_landmarks(frame)

        if landmarks is not None:
            pixel_lm = extractor.landmarks_to_pixels(landmarks, frame)

            left_iris = extractor.get_left_iris_points(pixel_lm)
            right_iris = extractor.get_right_iris_points(pixel_lm)

            result = estimator.update(left_iris, right_iris)

            # Draw iris circles
            for pt in left_iris:
                cv2.circle(frame, tuple(pt), 2, (0, 255, 0), -1)
            for pt in right_iris:
                cv2.circle(frame, tuple(pt), 2, (0, 255, 0), -1)

            if not result["baseline_ready"]:
                msg = f"Calibrating... {result['baseline_pct']}%"
                cv2.putText(frame, msg, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            else:
                # Show live pupil data
                cv2.putText(frame,
                    f"Left:  {result['raw_left']:.1f}px  norm:{result['norm_left']:.3f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame,
                    f"Right: {result['raw_right']:.1f}px  norm:{result['norm_right']:.3f}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame,
                    f"Combined load signal: {result['combined']:.4f}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        else:
            cv2.putText(frame, "No face detected", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("GazeSync — Pupil Estimator", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    extractor.stop_camera()