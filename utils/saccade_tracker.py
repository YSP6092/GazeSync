import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from collections import deque
import config

class SaccadeTracker:
    def __init__(self):
        # Gaze position history
        self.gaze_history = deque(maxlen=300)
        self.velocity_history = deque(maxlen=300)

        # Fixation tracking
        self.fixation_start_frame = None
        self.fixation_center = None
        self.fixation_duration = 0.0
        self.total_fixations = 0

        # Saccade tracking
        self.total_saccades = 0
        self.saccade_velocity_history = deque(maxlen=150)

        # Microsaccade tracking
        self.microsaccade_history = deque(maxlen=150)
        self.microsaccade_count = 0

        # State
        self.frame_count = 0
        self.last_gaze = None
        self.in_saccade = False
        self.in_fixation = False

    # ─── Gaze Center Estimation ───────────────────────────────────

    def estimate_gaze_center(self, left_iris_points, right_iris_points):
        """
        Estimate the current gaze point as the average center
        of both iris landmark clusters.

        This gives us a 2D screen-space point (x, y) in pixels
        that represents where the person is roughly looking.

        Args:
            left_iris_points:  (4, 2) pixel array
            right_iris_points: (4, 2) pixel array

        Returns:
            gaze center as numpy array [x, y] in pixels
        """
        left_center  = np.mean(left_iris_points.astype(float),  axis=0)
        right_center = np.mean(right_iris_points.astype(float), axis=0)
        gaze_center  = (left_center + right_center) / 2.0
        return gaze_center

    # ─── Velocity Calculation ─────────────────────────────────────

    def calculate_velocity(self, current_gaze, last_gaze):
        """
        Calculate gaze velocity in pixels per second.

        Velocity = euclidean distance moved / time elapsed
        Time elapsed = 1 frame / FPS

        Args:
            current_gaze: [x, y] current frame gaze point
            last_gaze:    [x, y] previous frame gaze point

        Returns:
            velocity in pixels per second (float)
        """
        if last_gaze is None:
            return 0.0

        distance = np.linalg.norm(current_gaze - last_gaze)
        time_per_frame = 1.0 / config.FPS
        velocity = distance / time_per_frame
        return float(velocity)

    # ─── Saccade Detection ────────────────────────────────────────

    def detect_saccade(self, velocity):
        """
        Detect a saccade — a rapid, ballistic eye movement.

        A saccade is detected when gaze velocity exceeds
        SACCADE_VELOCITY_THRESHOLD pixels/second.

        Saccades are involuntary and very fast (50–500ms).
        Under high cognitive load, saccade frequency decreases
        because attention becomes more focused and sustained.

        Args:
            velocity: current gaze velocity in pixels/second

        Returns:
            True if currently in a saccade, False otherwise
        """
        is_saccade = velocity > config.SACCADE_VELOCITY_THRESHOLD

        if is_saccade and not self.in_saccade:
            self.total_saccades += 1
            self.in_saccade = True
        elif not is_saccade:
            self.in_saccade = False

        return is_saccade

    # ─── Microsaccade Detection ───────────────────────────────────

    def detect_microsaccade(self, velocity):
        """
        Detect microsaccades — tiny involuntary eye movements
        that occur during fixation (velocity 10–30 px/sec).

        Key research finding (Martinez-Conde et al., 2004):
        Microsaccades are SUPPRESSED under high cognitive load.
        When a person is overloaded, microsaccade rate drops to near zero.
        Detecting their ABSENCE is therefore a cognitive load signal.

        Args:
            velocity: current gaze velocity in pixels/second

        Returns:
            True if a microsaccade is occurring this frame
        """
        is_microsaccade = (
            config.MICROSACCADE_MAX_VELOCITY > velocity >
            config.MICROSACCADE_MAX_VELOCITY * 0.3
        )

        self.microsaccade_history.append(1 if is_microsaccade else 0)

        if is_microsaccade:
            self.microsaccade_count += 1

        return is_microsaccade

    # ─── Fixation Detection ───────────────────────────────────────

    def detect_fixation(self, current_gaze, velocity):
        """
        Detect fixations — periods where gaze stays in one region.

        A fixation is when velocity stays below saccade threshold
        for at least FIXATION_MIN_DURATION seconds.

        Under cognitive load, fixation duration INCREASES
        as the person stares at one thing while thinking hard.

        Args:
            current_gaze: [x, y] current gaze position
            velocity:     current gaze velocity

        Returns:
            dict with fixation info
        """
        is_fixating = velocity < config.SACCADE_VELOCITY_THRESHOLD

        if is_fixating:
            if self.fixation_start_frame is None:
                self.fixation_start_frame = self.frame_count
                self.fixation_center = current_gaze.copy()

            frames_fixating = self.frame_count - self.fixation_start_frame
            self.fixation_duration = frames_fixating / config.FPS

            if self.fixation_duration >= config.FIXATION_MIN_DURATION \
               and not self.in_fixation:
                self.in_fixation = True
                self.total_fixations += 1
        else:
            self.fixation_start_frame = None
            self.fixation_center = None
            self.fixation_duration = 0.0
            self.in_fixation = False

        return {
            "is_fixating":        is_fixating,
            "fixation_duration":  self.fixation_duration,
            "fixation_center":    self.fixation_center,
            "total_fixations":    self.total_fixations
        }

    # ─── Microsaccade Rate ────────────────────────────────────────

    def get_microsaccade_rate(self):
        """
        Get microsaccade rate over recent history window.

        Returns value between 0.0 (fully suppressed = high load)
        and 1.0 (normal microsaccade activity = low load).

        Note: we INVERT this so that higher values = higher load,
        consistent with other features in the pipeline.
        """
        if len(self.microsaccade_history) == 0:
            return 0.0

        raw_rate = float(np.mean(self.microsaccade_history))

        # Invert — suppression (low rate) signals high cognitive load
        suppression = 1.0 - raw_rate
        return suppression

    # ─── Rolling Saccade Velocity ─────────────────────────────────

    def get_mean_saccade_velocity(self):
        """
        Get rolling mean saccade velocity over recent frames.
        Higher mean velocity = more active gaze = lower load.
        Lower mean velocity  = more fixed gaze = higher load.
        """
        if len(self.saccade_velocity_history) == 0:
            return 0.0
        return float(np.mean(self.saccade_velocity_history))

    # ─── Main Update ──────────────────────────────────────────────

    def update(self, left_iris_points, right_iris_points):
        """
        Main function — call this every frame.

        Args:
            left_iris_points:  (4, 2) pixel array from EyeExtractor
            right_iris_points: (4, 2) pixel array from EyeExtractor

        Returns:
            dict with keys:
              gaze_x              — current gaze x position (pixels)
              gaze_y              — current gaze y position (pixels)
              velocity            — current gaze velocity (px/sec)
              mean_velocity       — rolling mean velocity
              is_saccade          — True if saccade this frame
              total_saccades      — total saccade count
              is_microsaccade     — True if microsaccade this frame
              microsaccade_rate   — suppression signal (0=low, 1=high load)
              is_fixating         — True if currently fixating
              fixation_duration   — current fixation duration (seconds)
              total_fixations     — total fixation count
        """
        self.frame_count += 1

        # Step 1 — estimate gaze center
        gaze = self.estimate_gaze_center(left_iris_points, right_iris_points)
        self.gaze_history.append(gaze)

        # Step 2 — calculate velocity
        velocity = self.calculate_velocity(gaze, self.last_gaze)
        self.velocity_history.append(velocity)
        self.saccade_velocity_history.append(velocity)
        self.last_gaze = gaze

        # Step 3 — detect saccade
        is_saccade = self.detect_saccade(velocity)

        # Step 4 — detect microsaccade
        is_microsaccade = self.detect_microsaccade(velocity)

        # Step 5 — detect fixation
        fixation_info = self.detect_fixation(gaze, velocity)

        # Step 6 — calculate summary features
        mean_velocity       = self.get_mean_saccade_velocity()
        microsaccade_rate   = self.get_microsaccade_rate()

        return {
            "gaze_x":             float(gaze[0]),
            "gaze_y":             float(gaze[1]),
            "velocity":           velocity,
            "mean_velocity":      mean_velocity,
            "is_saccade":         is_saccade,
            "total_saccades":     self.total_saccades,
            "is_microsaccade":    is_microsaccade,
            "microsaccade_rate":  microsaccade_rate,
            "is_fixating":        fixation_info["is_fixating"],
            "fixation_duration":  fixation_info["fixation_duration"],
            "total_fixations":    fixation_info["total_fixations"]
        }

    # ─── Reset ────────────────────────────────────────────────────

    def reset(self):
        """Reset all state."""
        self.__init__()
        print("[SaccadeTracker] Reset complete.")


if __name__ == "__main__":
    from utils.eye_extractor import EyeExtractor
    import cv2

    extractor = EyeExtractor()
    tracker   = SaccadeTracker()

    extractor.start_camera()
    print("[Test] Saccade tracker preview — press Q to quit.")
    print("[Test] Move your eyes around to see saccades detected.")

    while True:
        success, frame = extractor.read_frame()
        if not success:
            break

        landmarks = extractor.extract_landmarks(frame)

        if landmarks is not None:
            pixel_lm = extractor.landmarks_to_pixels(landmarks, frame)

            left_iris  = extractor.get_left_iris_points(pixel_lm)
            right_iris = extractor.get_right_iris_points(pixel_lm)

            result = tracker.update(left_iris, right_iris)

            # Draw gaze point
            gaze_pt = (int(result["gaze_x"]), int(result["gaze_y"]))
            cv2.circle(frame, gaze_pt, 6, (0, 255, 255), -1)

            # Color code by state
            if result["is_saccade"]:
                state_color = (0, 0, 255)
                state_text  = "SACCADE"
            elif result["is_fixating"]:
                state_color = (0, 255, 0)
                state_text  = f"FIXATING {result['fixation_duration']:.1f}s"
            else:
                state_color = (200, 200, 200)
                state_text  = "tracking"

            cv2.putText(frame,
                f"State: {state_text}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, state_color, 2)

            cv2.putText(frame,
                f"Velocity: {result['velocity']:.1f} px/s  "
                f"Saccades: {result['total_saccades']}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 0), 2)

            cv2.putText(frame,
                f"Microsaccade suppression: "
                f"{result['microsaccade_rate']:.3f}",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 200, 255), 2)

            cv2.putText(frame,
                f"Fixations: {result['total_fixations']}  "
                f"Mean vel: {result['mean_velocity']:.1f}",
                (10, 120), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 200, 255), 2)

        else:
            cv2.putText(frame, "No face detected",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2)

        cv2.imshow("GazeSync — Saccade Tracker", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    extractor.stop_camera()