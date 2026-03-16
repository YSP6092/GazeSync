# GazeSync — Real-Time Cognitive Load Estimator

A non-invasive, real-time cognitive load estimation system using only a standard webcam.

## What it does
GazeSync analyses 4 eye behaviour signals simultaneously:
- Pupil dilation
- Blink rate and PERCLOS
- Saccade velocity
- Microsaccade suppression

And classifies cognitive load into 4 levels: **Low / Medium / High / Overload**

## Tech Stack
- MediaPipe FaceMesh (478 landmarks)
- PyTorch LSTM with Attention
- OpenCV real-time pipeline
- Streamlit analytics dashboard

## Project Structure
```
GazeSync/
├── main.py
├── config.py
├── utils/
│   ├── eye_extractor.py
│   ├── pupil_estimator.py
│   ├── blink_detector.py
│   ├── saccade_tracker.py
│   └── feature_fusion.py
├── models/
│   ├── lstm_model.py
│   └── load_estimator.py
└── dashboard/
    └── app.py
```

## Setup
```bash
# Clone the repo
git clone https://github.com/YourUsername/GazeSync.git
cd GazeSync

# Create virtual environment
python3 -m venv gazesync_env
source gazesync_env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the system
python main.py

# Run the dashboard
streamlit run dashboard/app.py
```

## College Project
- B-Tech AIDS — Yeshwantrao Chavan College of Engineering, Nagpur
- Subject: Computer Vision
- Semester 6
