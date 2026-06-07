# ✋ Finger Counter using OpenCV

A real-time hand gesture finger counter using webcam, skin detection, and convexity defects.

## Requirements
- Python 3.x
- Webcam

## Install Dependencies
pip install -r requirements.txt

## Run
python finger_counter.py

## How it Works
- Detects skin color in HSV color space
- Finds convexity defects between fingers
- Uses cosine rule to count valid finger gaps

## Controls
- Press `ESC` to quit