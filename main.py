import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import pandas as pd
import time
import config

from utils.eye_extractor   import EyeExtractor
from utils.pupil_estimator import PupilEstimator
from utils.blink_detector  import BlinkDetector
from utils.saccade_tracker import SaccadeTracker
from utils.feature_fusion  import FeatureFusion
from models.load_estimator import LoadEstimator

class GazeSync:
    def __init__(self):
        print("\n" + "="*50)
        print("  GazeSync — Cognitive Load Estimator")
        print("="*50)

        print("\n[GazeSync] Initialising modules...")

        self.extractor  = EyeExtractor()
        self.estimator  = PupilEstimator()
        self.detector   = BlinkDetector()
        self.tracker    = SaccadeTracker()
        self.fusion     = FeatureFusion()
        self.load_est   = LoadEstimator(use_lstm=True)

        # Session logging
        self.session_log = []
        self.session_start = None
        self.frame_count = 0
        self.fps_counter = 0
        self.fps_timer   = time.time()
        self.current_fps = 0.0

        # Prediction smoothing
        self.last_result = None

        print("[GazeSync] All modules ready.\n")

    # ─── FPS Counter ──────────────────────────────────────────────

    def update_fps(self):
        """Calculate and update the live FPS counter."""
        self.fps_counter += 1
        elapsed = time.time() - self.fps_timer
        if elapsed >= 1.0:
            self.current_fps = self.fps_counter / elapsed
            self.fps_counter = 0
            self.fps_timer   = time.time()

    # ─── Session Logging ──────────────────────────────────────────

    def log_frame(self, load_result, fusion_result, blink_result, saccade_result):
        """Log one frame of data to the session log."""
        elapsed = time.time() - self.session_start
        summary = fusion_result.get("summary", {})

        self.session_log.append({
            "timestamp":      round(elapsed, 3),
            "frame":          self.frame_count,
            "load_class":     load_result["class_id"],
            "load_label":     load_result["label"],
            "pupil_left":     summary.get("Pupil L", 0),
            "pupil_right":    summary.get("Pupil R", 0),
            "ear_left":       summary.get("EAR L", 0),
            "ear_right":      summary.get("EAR R", 0),
            "blink_rate":     summary.get("Blink rate", 0),
            "saccade_vel":    summary.get("Saccade vel", 0),
            "perclos":        summary.get("PERCLOS", 0),
            "total_blinks":   blink_result.get("total_blinks", 0),
            "total_saccades": saccade_result.get("total_saccades", 0),
        })

    def save_session(self):
        """Save session log to CSV file."""
        if not self.session_log:
            print("[GazeSync] No session data to save.")
            return

        df = pd.DataFrame(self.session_log)
        path = config.SESSION_LOG_FILE
        df.to_csv(path, index=False)
        print(f"[GazeSync] Session saved → {path}")
        print(f"[GazeSync] Total frames logged: {len(df)}")

        # Print quick summary
        print("\n── Session Summary ──────────────────────")
        print(f"Duration:      {df['timestamp'].max():.1f} seconds")
        print(f"Total blinks:  {df['total_blinks'].max()}")
        print(f"Avg blink rate:{df['blink_rate'].mean():.1f} /min")
        print(f"Avg load:      {df['load_label'].mode()[0]}")
        dist = df['load_label'].value_counts(normalize=True) * 100
        for label, pct in dist.items():
            print(f"  {label:<10} {pct:.1f}%")
        print("─────────────────────────────────────────\n")

    # ─── Overlay Drawing ──────────────────────────────────────────

    def draw_status_bar(self, frame, load_result, phase):
        """Draw the top status bar with load label and confidence."""
        h, w = frame.shape[:2]
        color = load_result["color_bgr"]
        label = load_result["label"]

        # Background bar
        cv2.rectangle(frame, (0, 0), (w, 52), (20, 20, 20), -1)

        # Colored left accent
        cv2.rectangle(frame, (0, 0), (8, 52), color, -1)

        # Load label
        cv2.putText(frame, f"Cognitive Load: {label}",
            (20, 34), cv2.FONT_HERSHEY_SIMPLEX,
            1.0, color, 2)

        # FPS top right
        cv2.putText(frame,
            f"FPS: {self.current_fps:.1f}",
            (w - 120, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (180, 180, 180), 1)

        # Phase indicator if not fully ready
        if phase != "running":
            cv2.putText(frame, phase,
                (w // 2 - 100, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 200, 255), 2)

    def draw_feature_panel(self, frame, fusion_result, blink_result, saccade_result):
        """Draw the left side feature panel."""
        h, w = frame.shape[:2]
        summary = fusion_result.get("summary", {})

        # Semi-transparent background panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 56), (210, 56 + 190), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        y = 78
        cv2.putText(frame, "Features",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (150, 150, 150), 1)
        y += 22

        feature_items = [
            ("Pupil L",   f"{summary.get('Pupil L', 0):+.3f}"),
            ("Pupil R",   f"{summary.get('Pupil R', 0):+.3f}"),
            ("EAR",       f"{summary.get('EAR L', 0):.3f}"),
            ("Blink/min", f"{summary.get('Blink rate', 0):.1f}"),
            ("Saccade",   f"{summary.get('Saccade vel', 0):.1f}px/s"),
            ("PERCLOS",   f"{summary.get('PERCLOS', 0):.3f}"),
            ("Blinks",    f"{blink_result.get('total_blinks', 0)}"),
        ]

        for label, value in feature_items:
            cv2.putText(frame, f"{label:<10} {value}",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (200, 200, 200), 1)
            y += 20

    def draw_probability_bars(self, frame, probs):
        """Draw the 4 class probability bars on the right side."""
        h, w = frame.shape[:2]

        # Panel background
        overlay = frame.copy()
        cv2.rectangle(overlay, (w - 160, 56), (w, 56 + 120), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        y = 76
        bar_w = 100
        colors = list(config.LOAD_COLORS.values())

        cv2.putText(frame, "Probabilities",
            (w - 155, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (150, 150, 150), 1)
        y += 18

        for i, (label, prob) in enumerate(probs.items()):
            fill = int(bar_w * prob)
            bx   = w - 155

            # Background bar
            cv2.rectangle(frame, (bx, y), (bx + bar_w, y + 12),
                (50, 50, 50), -1)
            # Filled bar
            if fill > 0:
                cv2.rectangle(frame, (bx, y), (bx + fill, y + 12),
                    colors[i], -1)

            # Label and percentage
            cv2.putText(frame, f"{label}",
                (bx, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
            cv2.putText(frame, f"{prob*100:.0f}%",
                (bx + bar_w + 4, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
            y += 22

    def draw_gaze_point(self, frame, saccade_result, load_result):
        """Draw a colored gaze dot on the frame."""
        gx = int(saccade_result.get("gaze_x", 0))
        gy = int(saccade_result.get("gaze_y", 0))
        color = load_result["color_bgr"]

        # Outer ring
        cv2.circle(frame, (gx, gy), 10, color, 1)
        # Inner dot
        cv2.circle(frame, (gx, gy), 3, color, -1)

    def draw_blink_flash(self, frame, blink_result):
        """Flash the screen border briefly when a blink is detected."""
        if blink_result.get("blink_now", False):
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, h), (0, 255, 255), 3)

    def draw_calibration_overlay(self, frame, phase, pct):
        """Draw calibration progress overlay."""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        cx, cy = w // 2, h // 2

        cv2.putText(frame, "GazeSync",
            (cx - 80, cy - 60),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 2)

        cv2.putText(frame, phase,
            (cx - 120, cy - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

        # Progress bar
        bar_w = 300
        bx = cx - bar_w // 2
        cv2.rectangle(frame, (bx, cy + 10), (bx + bar_w, cy + 30),
            (60, 60, 60), -1)
        fill = int(bar_w * pct / 100)
        if fill > 0:
            cv2.rectangle(frame, (bx, cy + 10),
                (bx + fill, cy + 30), (0, 200, 255), -1)

        cv2.putText(frame, f"{pct}%",
            (cx - 15, cy + 55),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        cv2.putText(frame, "Look straight at the camera",
            (cx - 130, cy + 80),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        cv2.putText(frame, "Press Q to quit",
            (cx - 70, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

    def draw_controls_hint(self, frame):
        """Draw keyboard shortcut hints at the bottom."""
        h, w = frame.shape[:2]
        hints = "Q: quit   S: save session   R: reset"
        cv2.putText(frame, hints,
            (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (100, 100, 100), 1)

    # ─── Main Loop ────────────────────────────────────────────────

    def run(self):
        """
        Main real-time loop.

        Phases:
          1. Baseline calibration (3 seconds)
          2. Window filling (1 second)
          3. Running — full cognitive load output

        Keyboard controls:
          Q — quit and save session
          S — save session to CSV without quitting
          R — reset all modules and recalibrate
        """
        self.extractor.start_camera()
        self.session_start = time.time()

        print("[GazeSync] Running — press Q to quit, S to save, R to reset")
        print("[GazeSync] Phase 1: Look at the camera to calibrate baseline...\n")

        while True:
            # ── Read frame ────────────────────────────────────────
            success, frame = self.extractor.read_frame()
            if not success:
                print("[GazeSync] Camera read failed.")
                break

            self.frame_count += 1
            self.update_fps()

            # ── Extract landmarks ─────────────────────────────────
            landmarks = self.extractor.extract_landmarks(frame)

            if landmarks is None:
                cv2.putText(frame,
                    "No face detected — please look at camera",
                    (80, frame.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)
                cv2.imshow("GazeSync", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            pixel_lm = self.extractor.landmarks_to_pixels(landmarks, frame)

            left_iris  = self.extractor.get_left_iris_points(pixel_lm)
            right_iris = self.extractor.get_right_iris_points(pixel_lm)
            left_eye   = self.extractor.get_left_eye_points(pixel_lm)
            right_eye  = self.extractor.get_right_eye_points(pixel_lm)

            # ── Run all detectors ─────────────────────────────────
            pupil_result   = self.estimator.update(left_iris, right_iris)
            blink_result   = self.detector.update(left_eye, right_eye)
            saccade_result = self.tracker.update(left_iris, right_iris)
            fusion_result  = self.fusion.update(
                pupil_result, blink_result, saccade_result
            )
            load_result    = self.load_est.update(
                fusion_result, blink_result, saccade_result
            )

            # ── Log frame data ────────────────────────────────────
            self.log_frame(
                load_result, fusion_result,
                blink_result, saccade_result
            )

            # ── Determine phase ───────────────────────────────────
            if not pupil_result["baseline_ready"]:
                phase = "calibrating"
                pct   = pupil_result["baseline_pct"]
                self.draw_calibration_overlay(
                    frame, "Calibrating baseline...", pct
                )

            elif not fusion_result["window_ready"]:
                phase = "warming up"
                pct   = fusion_result["window_pct"]
                self.draw_calibration_overlay(
                    frame, "Warming up...", pct
                )

            else:
                phase = "running"

                # Draw all overlays
                self.draw_status_bar(frame, load_result, phase)
                self.draw_feature_panel(
                    frame, fusion_result, blink_result, saccade_result
                )
                self.draw_probability_bars(frame, load_result["probs"])
                self.draw_gaze_point(frame, saccade_result, load_result)
                self.draw_blink_flash(frame, blink_result)
                self.draw_controls_hint(frame)

            # ── Show frame ────────────────────────────────────────
            cv2.imshow("GazeSync", frame)

            # ── Keyboard controls ─────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("\n[GazeSync] Quitting...")
                break

            elif key == ord('s'):
                print("\n[GazeSync] Saving session...")
                self.save_session()

            elif key == ord('r'):
                print("\n[GazeSync] Resetting all modules...")
                self.estimator.reset()
                self.detector.reset()
                self.tracker.reset()
                self.fusion.reset()
                self.load_est.reset()
                self.session_log = []
                self.session_start = time.time()
                print("[GazeSync] Reset complete — recalibrating...\n")

        # ── Cleanup ───────────────────────────────────────────────
        self.extractor.stop_camera()
        self.save_session()


if __name__ == "__main__":
    app = GazeSync()
    app.run()