import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from collections import deque
import config

class FeatureFusion:
    def __init__(self):
        # Sliding window buffer — stores last SEQUENCE_LENGTH feature vectors
        self.window = deque(maxlen=config.SEQUENCE_LENGTH)

        # Per-feature history for normalisation
        self.feature_history = {
            "pupil_left":     deque(maxlen=300),
            "pupil_right":    deque(maxlen=300),
            "ear_left":       deque(maxlen=300),
            "ear_right":      deque(maxlen=300),
            "blink_rate":     deque(maxlen=300),
            "saccade_vel":    deque(maxlen=300),
            "perclos":        deque(maxlen=300),
        }

        # Running statistics for online normalisation
        self.feature_means = {}
        self.feature_stds  = {}

        self.frame_count = 0
        self.window_ready = False

    # ─── Feature Assembly ─────────────────────────────────────────

    def assemble_features(self, pupil_result, blink_result, saccade_result):
        """
        Assemble the 7 raw features from all three detector outputs.

        The 7 features are:
          0. pupil_left       — normalised left pupil dilation
          1. pupil_right      — normalised right pupil dilation
          2. ear_left         — left eye aspect ratio
          3. ear_right        — right eye aspect ratio
          4. blink_rate       — blinks per minute (normalised to 0-1)
          5. saccade_velocity — mean gaze velocity (normalised to 0-1)
          6. perclos          — percentage eye closure (0-1)

        Args:
            pupil_result:   dict from PupilEstimator.update()
            blink_result:   dict from BlinkDetector.update()
            saccade_result: dict from SaccadeTracker.update()

        Returns:
            numpy array of shape (7,) with raw feature values
        """
        # Normalise blink rate to 0-1 range
        # Normal range is 0-40 blinks/min — clip and scale
        blink_rate_norm = np.clip(blink_result["blink_rate"] / 40.0, 0.0, 1.0)

        # Normalise saccade velocity to 0-1 range
        # Normal range is 0-300 px/sec — clip and scale
        saccade_vel_norm = np.clip(
            saccade_result["mean_velocity"] / 300.0, 0.0, 1.0
        )

        features = np.array([
            np.clip(pupil_result["smooth_left"],  -1.0, 1.0),
            np.clip(pupil_result["smooth_right"], -1.0, 1.0),
            np.clip(blink_result["ear_left"],      0.0, 1.0),
            np.clip(blink_result["ear_right"],     0.0, 1.0),
            blink_rate_norm,
            saccade_vel_norm,
            np.clip(blink_result["perclos"],       0.0, 1.0),
        ], dtype=np.float32)

        return features

    # ─── Feature History Update ───────────────────────────────────

    def update_history(self, features):
        """
        Store each feature value in its history buffer.
        Used for computing running statistics and display.
        """
        keys = list(self.feature_history.keys())
        for i, key in enumerate(keys):
            self.feature_history[key].append(float(features[i]))

    # ─── Online Normalisation ─────────────────────────────────────

    def compute_running_stats(self):
        """
        Compute running mean and std for each feature
        from its history buffer.

        This is used for z-score normalisation before
        feeding features into the LSTM. Z-scoring makes
        the model more robust across different users and
        lighting conditions.
        """
        for key, history in self.feature_history.items():
            if len(history) < 10:
                self.feature_means[key] = 0.0
                self.feature_stds[key]  = 1.0
            else:
                arr = np.array(history)
                self.feature_means[key] = float(np.mean(arr))
                std = float(np.std(arr))
                self.feature_stds[key]  = std if std > 1e-6 else 1.0

    def zscore_features(self, features):
        """
        Apply z-score normalisation to feature vector.

        Z-score = (value - mean) / std

        This centres each feature around 0 with unit variance,
        making the LSTM training much more stable and the
        model subject-independent.

        Args:
            features: raw feature array of shape (7,)

        Returns:
            normalised feature array of shape (7,)
        """
        keys = list(self.feature_history.keys())
        normalised = features.copy()

        for i, key in enumerate(keys):
            mean = self.feature_means.get(key, 0.0)
            std  = self.feature_stds.get(key,  1.0)
            normalised[i] = (features[i] - mean) / std

        return normalised

    # ─── Sliding Window ───────────────────────────────────────────

    def update_window(self, features_normalised):
        """
        Add the current frame's feature vector to the sliding window.

        The window always holds the last SEQUENCE_LENGTH frames.
        Once full, it is ready to feed into the LSTM.

        Args:
            features_normalised: z-scored feature array of shape (7,)
        """
        self.window.append(features_normalised)

        if len(self.window) >= config.SEQUENCE_LENGTH:
            self.window_ready = True

    def get_window_tensor(self):
        """
        Return the current sliding window as a numpy array
        ready to feed into the LSTM.

        Returns:
            numpy array of shape (SEQUENCE_LENGTH, INPUT_FEATURES)
            i.e. (30, 7) — 30 frames of 7 features each
            or None if window is not yet full
        """
        if not self.window_ready:
            return None

        window_array = np.array(list(self.window), dtype=np.float32)
        return window_array

    def is_ready(self):
        """Return True once the sliding window is full."""
        return self.window_ready

    def get_fill_progress(self):
        """Return window fill progress as percentage 0-100."""
        return min(int(len(self.window) / config.SEQUENCE_LENGTH * 100), 100)

    # ─── Feature Summary ──────────────────────────────────────────

    def get_feature_summary(self, features):
        """
        Return a human-readable summary of current feature values.
        Used for dashboard display and debugging.

        Args:
            features: raw feature array of shape (7,)

        Returns:
            dict mapping feature names to current values
        """
        return {
            "Pupil L":      round(float(features[0]), 4),
            "Pupil R":      round(float(features[1]), 4),
            "EAR L":        round(float(features[2]), 3),
            "EAR R":        round(float(features[3]), 3),
            "Blink rate":   round(float(features[4]) * 40, 1),
            "Saccade vel":  round(float(features[5]) * 300, 1),
            "PERCLOS":      round(float(features[6]), 3),
        }

    # ─── Main Update ──────────────────────────────────────────────

    def update(self, pupil_result, blink_result, saccade_result):
        """
        Main function — call this every frame.

        Takes outputs from all three detectors, assembles
        and normalises the feature vector, updates the
        sliding window, and returns everything needed
        for the LSTM and dashboard.

        Args:
            pupil_result:   dict from PupilEstimator.update()
            blink_result:   dict from BlinkDetector.update()
            saccade_result: dict from SaccadeTracker.update()

        Returns:
            dict with keys:
              features_raw    — raw 7-feature numpy array
              features_norm   — z-scored 7-feature numpy array
              window_tensor   — (30, 7) array or None if not ready
              window_ready    — True once window is full
              window_pct      — fill progress 0-100
              summary         — human readable feature dict
        """
        self.frame_count += 1

        # Step 1 — assemble raw features
        features_raw = self.assemble_features(
            pupil_result, blink_result, saccade_result
        )

        # Step 2 — update history buffers
        self.update_history(features_raw)

        # Step 3 — compute running statistics
        self.compute_running_stats()

        # Step 4 — z-score normalise
        features_norm = self.zscore_features(features_raw)

        # Step 5 — update sliding window
        self.update_window(features_norm)

        # Step 6 — get window tensor for LSTM
        window_tensor = self.get_window_tensor()

        # Step 7 — build summary
        summary = self.get_feature_summary(features_raw)

        return {
            "features_raw":   features_raw,
            "features_norm":  features_norm,
            "window_tensor":  window_tensor,
            "window_ready":   self.window_ready,
            "window_pct":     self.get_fill_progress(),
            "summary":        summary,
        }

    # ─── Reset ────────────────────────────────────────────────────

    def reset(self):
        """Reset all state and history."""
        self.__init__()
        print("[FeatureFusion] Reset complete.")


if __name__ == "__main__":
    from utils.eye_extractor import EyeExtractor
    from utils.pupil_estimator import PupilEstimator
    from utils.blink_detector import BlinkDetector
    from utils.saccade_tracker import SaccadeTracker
    import cv2

    extractor = EyeExtractor()
    estimator = PupilEstimator()
    detector  = BlinkDetector()
    tracker   = SaccadeTracker()
    fusion    = FeatureFusion()

    extractor.start_camera()
    print("[Test] Feature fusion preview — press Q to quit.")
    print("[Test] Waiting for all systems to initialise...")

    while True:
        success, frame = extractor.read_frame()
        if not success:
            break

        landmarks = extractor.extract_landmarks(frame)

        if landmarks is not None:
            pixel_lm = extractor.landmarks_to_pixels(landmarks, frame)

            left_iris  = extractor.get_left_iris_points(pixel_lm)
            right_iris = extractor.get_right_iris_points(pixel_lm)
            left_eye   = extractor.get_left_eye_points(pixel_lm)
            right_eye  = extractor.get_right_eye_points(pixel_lm)

            pupil_result   = estimator.update(left_iris, right_iris)
            blink_result   = detector.update(left_eye, right_eye)
            saccade_result = tracker.update(left_iris, right_iris)
            fusion_result  = fusion.update(
                pupil_result, blink_result, saccade_result
            )

            y = 30
            if not pupil_result["baseline_ready"]:
                cv2.putText(frame,
                    f"Calibrating baseline... "
                    f"{pupil_result['baseline_pct']}%",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 200, 255), 2)
            elif not fusion_result["window_ready"]:
                cv2.putText(frame,
                    f"Filling window... "
                    f"{fusion_result['window_pct']}%",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 200, 255), 2)
            else:
                summary = fusion_result["summary"]
                for label, value in summary.items():
                    cv2.putText(frame,
                        f"{label}: {value}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 0), 1)
                    y += 26

                # Show window shape confirmation
                w = fusion_result["window_tensor"]
                cv2.putText(frame,
                    f"Window shape: {w.shape} — LSTM ready",
                    (10, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 1)

        else:
            cv2.putText(frame, "No face detected",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2)

        cv2.imshow("GazeSync — Feature Fusion", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    extractor.stop_camera()