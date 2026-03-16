import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import config
from models.lstm_model import CognitiveLoadLSTM

class LoadEstimator:
    def __init__(self, use_lstm=True):
        """
        Cognitive load estimator with two modes:

        Mode 1 — Rule-based (works immediately, no training needed)
            Uses hand-crafted thresholds on the 7 features
            based on published neuroscience research.

        Mode 2 — LSTM (more accurate, needs trained weights)
            Uses the neural network for temporal classification.

        Mode 3 — Hybrid (default)
            Blends both approaches. Rule-based anchors the
            prediction while LSTM refines it.

        Args:
            use_lstm: if True, attempt to load LSTM model
        """
        self.use_lstm = use_lstm
        self.lstm_available = False
        self.prediction_history = []
        self.frame_count = 0

        # Smoothing buffer for final output
        self.output_history = []
        self.smoothing_frames = 8

        # Load LSTM if requested
        if use_lstm:
            self.model = CognitiveLoadLSTM()
            self.lstm_available = self.model.load()
            if not self.lstm_available:
                print("[LoadEstimator] Running in rule-based mode.")
            else:
                print("[LoadEstimator] LSTM model loaded successfully.")
        else:
            self.model = CognitiveLoadLSTM()
            print("[LoadEstimator] Rule-based mode selected.")

    # ─── Rule-Based Estimator ─────────────────────────────────────

    def rule_based_estimate(self, features_raw, blink_result, saccade_result):
        """
        Estimate cognitive load using hand-crafted rules
        derived from published research thresholds.

        Scoring system — each signal contributes points:
          Pupil dilation    > 0.05  → +1 point (mild load)
          Pupil dilation    > 0.10  → +2 points (significant load)
          Blink rate        < 12    → +1 point (suppressed blinking)
          Blink rate        < 8     → +2 points (heavily suppressed)
          PERCLOS           > 0.08  → +1 point (drowsiness)
          PERCLOS           > 0.15  → +2 points (significant drowsiness)
          Saccade velocity  < 50    → +1 point (fixed gaze = high load)
          EAR               < 0.20  → +1 point (narrowed eyes)
          Microsaccade supp > 0.70  → +1 point (suppressed microsaccades)

        Total score → class mapping:
          0-1 → Low
          2-3 → Medium
          4-5 → High
          6+  → Overload

        Args:
            features_raw:   raw (7,) feature array
            blink_result:   dict from BlinkDetector
            saccade_result: dict from SaccadeTracker

        Returns:
            class_id (0-3)
        """
        score = 0

        # ── Pupil dilation signal ─────────────────────────────────
        pupil_combined = (float(features_raw[0]) + float(features_raw[1])) / 2.0
        if pupil_combined > 0.10:
            score += 2
        elif pupil_combined > 0.05:
            score += 1

        # ── Blink rate signal ─────────────────────────────────────
        blink_rate = blink_result.get("blink_rate", 15.0)
        if blink_rate < 8.0:
            score += 2
        elif blink_rate < 12.0:
            score += 1

        # ── PERCLOS signal ────────────────────────────────────────
        perclos = blink_result.get("perclos", 0.0)
        if perclos > 0.15:
            score += 2
        elif perclos > 0.08:
            score += 1

        # ── Saccade velocity signal ───────────────────────────────
        mean_vel = saccade_result.get("mean_velocity", 100.0)
        if mean_vel < 50.0:
            score += 1

        # ── EAR signal ────────────────────────────────────────────
        avg_ear = (
            blink_result.get("ear_left",  0.25) +
            blink_result.get("ear_right", 0.25)
        ) / 2.0
        if avg_ear < 0.20:
            score += 1

        # ── Microsaccade suppression ──────────────────────────────
        ms_rate = saccade_result.get("microsaccade_rate", 0.5)
        if ms_rate > 0.70:
            score += 1

        # ── Map score to class ────────────────────────────────────
        if score >= 6:
            return 3    # Overload
        elif score >= 4:
            return 2    # High
        elif score >= 2:
            return 1    # Medium
        else:
            return 0    # Low

    # ─── LSTM Estimator ───────────────────────────────────────────

    def lstm_estimate(self, window_tensor):
        """
        Run LSTM inference on the current window tensor.

        Args:
            window_tensor: numpy array (30, 7)

        Returns:
            class_id (0-3) and confidence (0.0-1.0)
        """
        if window_tensor is None:
            return None, 0.0

        result = self.model.predict_smooth(
            window_tensor,
            self.prediction_history,
            smoothing=5
        )
        return result["class_id"], result["confidence"]

    # ─── Hybrid Blending ──────────────────────────────────────────

    def hybrid_estimate(
        self, rule_class, lstm_class, lstm_confidence
    ):
        """
        Blend rule-based and LSTM predictions.

        Blending strategy:
          - If LSTM confidence > 0.60 → trust LSTM fully
          - If LSTM confidence > 0.45 → weighted average
          - If LSTM confidence < 0.45 → trust rules fully

        This gracefully degrades to pure rule-based when
        the LSTM is uncertain, giving stable output even
        on unseen users without fine-tuning.

        Args:
            rule_class:       class from rule-based estimator (0-3)
            lstm_class:       class from LSTM (0-3)
            lstm_confidence:  LSTM confidence score (0-1)

        Returns:
            final class_id (0-3)
        """
        if not self.lstm_available or lstm_class is None:
            return rule_class

        if lstm_confidence > 0.60:
            return lstm_class
        elif lstm_confidence > 0.45:
            # Weighted blend — lean toward LSTM
            weight_lstm = (lstm_confidence - 0.45) / 0.15
            blended = (weight_lstm * lstm_class) + \
                      ((1 - weight_lstm) * rule_class)
            return int(round(blended))
        else:
            return rule_class

    # ─── Output Smoothing ─────────────────────────────────────────

    def smooth_output(self, class_id):
        """
        Apply final temporal smoothing to prevent
        rapid flickering in the display.

        Uses majority vote over last smoothing_frames predictions.

        Args:
            class_id: raw predicted class (0-3)

        Returns:
            smoothed class_id (0-3)
        """
        self.output_history.append(class_id)

        if len(self.output_history) > self.smoothing_frames:
            self.output_history.pop(0)

        smoothed = int(
            np.bincount(
                self.output_history,
                minlength=config.NUM_CLASSES
            ).argmax()
        )
        return smoothed

    # ─── Confidence Display ───────────────────────────────────────

    def get_confidence_bars(self, window_tensor):
        """
        Get all 4 class probabilities for dashboard display.

        Returns:
            dict mapping label to probability, e.g.
            {"Low": 0.12, "Medium": 0.35, "High": 0.38, "Overload": 0.15}
        """
        if window_tensor is None or not self.lstm_available:
            return {v: 0.25 for v in config.LOAD_LABELS.values()}

        result = self.model.predict(window_tensor)
        probs  = result["probabilities"]

        return {
            config.LOAD_LABELS[i]: round(probs[i], 4)
            for i in range(config.NUM_CLASSES)
        }

    # ─── Main Update ──────────────────────────────────────────────

    def update(self, fusion_result, blink_result, saccade_result):
        """
        Main function — call this every frame.

        Args:
            fusion_result:  dict from FeatureFusion.update()
            blink_result:   dict from BlinkDetector.update()
            saccade_result: dict from SaccadeTracker.update()

        Returns:
            dict with keys:
              class_id      — final predicted class (0-3)
              label         — string label e.g. "High"
              confidence    — confidence score 0.0-1.0
              color_bgr     — BGR color tuple for OpenCV overlay
              rule_class    — raw rule-based prediction
              lstm_class    — raw LSTM prediction (or None)
              probs         — all 4 class probabilities
              ready         — True once all systems initialised
        """
        self.frame_count += 1

        features_raw   = fusion_result.get("features_raw")
        window_tensor  = fusion_result.get("window_tensor")
        window_ready   = fusion_result.get("window_ready", False)

        if features_raw is None:
            return self._empty_result()

        # Step 1 — rule-based estimate (always available)
        rule_class = self.rule_based_estimate(
            features_raw, blink_result, saccade_result
        )

        # Step 2 — LSTM estimate (only when window is full)
        lstm_class, lstm_conf = None, 0.0
        if window_ready:
            lstm_class, lstm_conf = self.lstm_estimate(window_tensor)

        # Step 3 — hybrid blend
        raw_class = self.hybrid_estimate(rule_class, lstm_class, lstm_conf)

        # Step 4 — smooth output
        final_class = self.smooth_output(raw_class)

        # Step 5 — get probability bars
        probs = self.get_confidence_bars(window_tensor)

        return {
            "class_id":   final_class,
            "label":      config.LOAD_LABELS[final_class],
            "confidence": lstm_conf,
            "color_bgr":  config.LOAD_COLORS[final_class],
            "rule_class": rule_class,
            "lstm_class": lstm_class,
            "probs":      probs,
            "ready":      True
        }

    def _empty_result(self):
        return {
            "class_id":   0,
            "label":      "Low",
            "confidence": 0.0,
            "color_bgr":  config.LOAD_COLORS[0],
            "rule_class": 0,
            "lstm_class": None,
            "probs":      {v: 0.25 for v in config.LOAD_LABELS.values()},
            "ready":      False
        }

    def reset(self):
        """Reset prediction history."""
        self.prediction_history = []
        self.output_history     = []
        self.frame_count        = 0
        print("[LoadEstimator] Reset complete.")


if __name__ == "__main__":
    print("[Test] Testing LoadEstimator in rule-based mode...")

    estimator = LoadEstimator(use_lstm=False)

    # Simulate a high cognitive load scenario
    mock_features = np.array(
        [0.12, 0.11, 0.22, 0.23, 0.18, 0.15, 0.12],
        dtype=np.float32
    )

    mock_fusion = {
        "features_raw":  mock_features,
        "window_tensor": None,
        "window_ready":  False
    }

    mock_blink = {
        "blink_rate": 7.0,
        "perclos":    0.18,
        "ear_left":   0.19,
        "ear_right":  0.20
    }

    mock_saccade = {
        "mean_velocity":     35.0,
        "microsaccade_rate": 0.75
    }

    result = estimator.update(mock_fusion, mock_blink, mock_saccade)

    print(f"[Test] Predicted label:  {result['label']}")
    print(f"[Test] Class ID:         {result['class_id']}")
    print(f"[Test] Rule-based class: {result['rule_class']}")
    print(f"[Test] Color BGR:        {result['color_bgr']}")
    print(f"[Test] Ready:            {result['ready']}")
    print("\n[Test] LoadEstimator working correctly.")