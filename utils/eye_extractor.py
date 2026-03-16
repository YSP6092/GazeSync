import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import mediapipe as mp
import numpy as np
import config

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat

class EyeExtractor:
    def __init__(self):
        base_options = mp_python.BaseOptions(
            model_asset_path=self._get_model_path()
        )
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=config.MAX_FACES,
            min_face_detection_confidence=config.MIN_DETECTION_CONF,
            min_face_presence_confidence=config.MIN_DETECTION_CONF,
            min_tracking_confidence=config.MIN_TRACKING_CONF
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
        self.cap = None

    def _get_model_path(self):
        """Download and cache the face landmarker model."""
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models",
            "face_landmarker.task"
        )
        if not os.path.exists(model_path):
            print("[EyeExtractor] Downloading face landmarker model...")
            import urllib.request
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            urllib.request.urlretrieve(url, model_path)
            print("[EyeExtractor] Model downloaded successfully.")
        return model_path

    # ─── Camera Control ───────────────────────────────────────────

    def start_camera(self):
        """Open the webcam and set resolution."""
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.FPS)

        if not self.cap.isOpened():
            raise RuntimeError(
                "Cannot open camera. Try changing CAMERA_INDEX in config.py"
            )
        print("[EyeExtractor] Camera started successfully.")

    def stop_camera(self):
        """Release the webcam and close all OpenCV windows."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("[EyeExtractor] Camera stopped.")

    # ─── Frame Capture ────────────────────────────────────────────

    def read_frame(self):
        """
        Capture one frame from webcam.
        Returns (success, frame) where frame is BGR numpy array.
        """
        if not self.cap:
            raise RuntimeError("Camera not started. Call start_camera() first.")
        success, frame = self.cap.read()
        if not success:
            return False, None
        frame = cv2.flip(frame, 1)
        return True, frame

    # ─── Landmark Extraction ──────────────────────────────────────

    def extract_landmarks(self, frame):
        """
        Run MediaPipe FaceLandmarker on a frame.
        Returns landmark array of shape (478, 3) or None if no face detected.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
        results = self.face_landmarker.detect(mp_image)

        if not results.face_landmarks:
            return None

        landmarks = np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.face_landmarks[0]
        ], dtype=np.float32)

        return landmarks

    # ─── Coordinate Conversion ────────────────────────────────────

    def landmarks_to_pixels(self, landmarks, frame):
        """
        Convert normalized landmarks (0.0–1.0) to pixel coordinates.
        Returns array of shape (N, 2) with integer pixel (x, y).
        """
        h, w = frame.shape[:2]
        pixels = np.zeros((len(landmarks), 2), dtype=np.int32)
        pixels[:, 0] = (landmarks[:, 0] * w).astype(np.int32)
        pixels[:, 1] = (landmarks[:, 1] * h).astype(np.int32)
        return pixels

    # ─── Region Extractors ────────────────────────────────────────

    def get_left_iris_points(self, pixel_landmarks):
        return pixel_landmarks[config.LEFT_IRIS]

    def get_right_iris_points(self, pixel_landmarks):
        return pixel_landmarks[config.RIGHT_IRIS]

    def get_left_eye_points(self, pixel_landmarks):
        indices = [
            config.LEFT_EYE_TOP, config.LEFT_EYE_BOTTOM,
            config.LEFT_EYE_LEFT, config.LEFT_EYE_RIGHT
        ]
        return pixel_landmarks[indices]

    def get_right_eye_points(self, pixel_landmarks):
        indices = [
            config.RIGHT_EYE_TOP, config.RIGHT_EYE_BOTTOM,
            config.RIGHT_EYE_LEFT, config.RIGHT_EYE_RIGHT
        ]
        return pixel_landmarks[indices]

    # ─── Debug Visualizer ─────────────────────────────────────────

    def draw_landmarks(self, frame, pixel_landmarks):
        """Draw iris and eye corner points on frame for debugging."""
        annotated = frame.copy()

        for pt in pixel_landmarks[config.LEFT_IRIS]:
            cv2.circle(annotated, tuple(pt), 2, (0, 255, 0), -1)
        for pt in pixel_landmarks[config.RIGHT_IRIS]:
            cv2.circle(annotated, tuple(pt), 2, (0, 255, 0), -1)

        for idx in [config.LEFT_EYE_TOP, config.LEFT_EYE_BOTTOM,
                    config.LEFT_EYE_LEFT, config.LEFT_EYE_RIGHT]:
            cv2.circle(annotated, tuple(pixel_landmarks[idx]), 3, (255, 0, 0), -1)

        for idx in [config.RIGHT_EYE_TOP, config.RIGHT_EYE_BOTTOM,
                    config.RIGHT_EYE_LEFT, config.RIGHT_EYE_RIGHT]:
            cv2.circle(annotated, tuple(pixel_landmarks[idx]), 3, (255, 0, 0), -1)

        return annotated

    # ─── Quick Test ───────────────────────────────────────────────

    def run_preview(self):
        """Live preview to test landmark extraction. Press Q to quit."""
        self.start_camera()
        print("[EyeExtractor] Preview running — press Q to quit.")

        while True:
            success, frame = self.read_frame()
            if not success:
                print("[EyeExtractor] Failed to read frame.")
                break

            landmarks = self.extract_landmarks(frame)

            if landmarks is not None:
                pixel_lm = self.landmarks_to_pixels(landmarks, frame)
                frame = self.draw_landmarks(frame, pixel_lm)
                cv2.putText(
                    frame,
                    f"Landmarks: {len(landmarks)} | Face detected",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2
                )
            else:
                cv2.putText(
                    frame,
                    "No face detected",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2
                )

            cv2.imshow("GazeSync — Eye Extractor Preview", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.stop_camera()


if __name__ == "__main__":
    extractor = EyeExtractor()
    extractor.run_preview()