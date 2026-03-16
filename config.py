import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ─── Camera Settings ─────────────────────────────────────────────
CAMERA_INDEX = 0          # 0 = default webcam, change to 1 if external
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30

# ─── MediaPipe FaceMesh Settings ─────────────────────────────────
MAX_FACES = 1
REFINE_LANDMARKS = True   # enables iris tracking (468 → 478 landmarks)
MIN_DETECTION_CONF = 0.7
MIN_TRACKING_CONF = 0.7

# ─── Iris & Pupil Settings ────────────────────────────────────────
# MediaPipe iris landmark indices
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# Eye corner landmarks for openness ratio
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_EYE_LEFT = 33
LEFT_EYE_RIGHT = 133

RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
RIGHT_EYE_LEFT = 362
RIGHT_EYE_RIGHT = 263

# Pupil baseline calibration frames
BASELINE_FRAMES = 90      # first 3 seconds used to establish baseline

# ─── Blink Detection Settings ────────────────────────────────────
EAR_THRESHOLD = 0.21      # Eye Aspect Ratio below this = eye closed
EAR_CONSEC_FRAMES = 2     # frames eye must be closed to count as blink
PERCLOS_WINDOW = 150      # frames for PERCLOS calculation (~5 seconds)

# ─── Saccade Detection Settings ──────────────────────────────────
SACCADE_VELOCITY_THRESHOLD = 80   # pixels/second — above this = saccade
FIXATION_MIN_DURATION = 0.1       # seconds — minimum fixation duration
MICROSACCADE_MAX_VELOCITY = 30    # pixels/second — microsaccade range

# ─── LSTM Model Settings ─────────────────────────────────────────
SEQUENCE_LENGTH = 30      # number of frames fed into LSTM at once
INPUT_FEATURES = 7        # pupil_L, pupil_R, EAR_L, EAR_R, blink_rate, saccade_vel, PERCLOS
HIDDEN_SIZE = 64
NUM_LAYERS = 2
NUM_CLASSES = 4           # 0=Low, 1=Medium, 2=High, 3=Overload
DROPOUT = 0.3

# ─── Cognitive Load Labels ───────────────────────────────────────
LOAD_LABELS = {
    0: "Low",
    1: "Medium",
    2: "High",
    3: "Overload"
}

LOAD_COLORS = {
    0: (0, 200, 100),     # green  — BGR format for OpenCV
    1: (0, 200, 255),     # yellow
    2: (0, 100, 255),     # orange
    3: (0, 0, 255)        # red
}

# ─── Signal Smoothing ────────────────────────────────────────────
SMOOTHING_WINDOW = 15     # frames for rolling average smoothing
BUTTERWORTH_ORDER = 3     # low-pass filter order for pupil signal
BUTTERWORTH_CUTOFF = 0.1  # normalized cutoff frequency (0–1)

# ─── Dashboard Settings ──────────────────────────────────────────
DASHBOARD_PORT = 8501
CHART_HISTORY = 300       # number of data points shown on live chart
SESSION_LOG_FILE = os.path.join(OUTPUT_DIR, "session_log.csv")