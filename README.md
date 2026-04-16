# TikTok Gesture Controller MVP

Local Windows desktop prototype that uses a laptop webcam to detect hand gestures and control TikTok web with OS-level keyboard input. The app does not use a browser extension, does not touch the DOM, and does not train a custom model.

## Features
- `Swipe Up` -> sends `PageDown` to move to the next video.
- `Swipe Down` -> sends `PageUp` to move back to the previous video.
- `Like` -> uses a `thumbs up hold` for about `0.3s`, then sends the `L` key.
- Blocks swipe while the hand is closed, to reduce accidental swipes.
- Shows a webcam preview with overlay for hand status, cooldown, last gesture, and last action.

## Tech Stack
- Python 3.12
- OpenCV
- MediaPipe Hands
- PyAutoGUI
- PyGetWindow

## Project Structure
```text
app.py
config.py
hand_tracker.py
gesture_detector.py
action_controller.py
utils.py
requirements.txt
README.md
```

## Setup On Windows
1. Create a virtual environment:
   ```powershell
   py -3.12 -m venv .venv
   ```
2. Activate the virtual environment:
   ```powershell
   .\\.venv\\Scripts\\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Run the app:
   ```powershell
   python app.py
   ```
5. On the first run, the app automatically downloads the official MediaPipe hand landmarker model into `models/hand_landmarker.task`.

## How To Demo With TikTok
1. Open TikTok web in a desktop browser.
2. Click inside the video area so the TikTok tab is the active window.
3. Place the webcam preview next to the browser so you can see the overlay while TikTok stays in the foreground.
4. Put one hand inside the webcam frame.
5. Test these gestures:
   - `Swipe Up`: open palm, clear upward movement. The app sends `PageDown`.
   - `Swipe Down`: open palm, clear downward movement. The app sends `PageUp`.
   - `Like`: show a thumbs up and hold it still for about `0.3s`. The app sends `L`.
6. Exit with `Q` or `ESC` while the preview window is focused. If the preview is not focused, use `Ctrl+C` in the terminal.

## Detection Rules
- Supports one hand only.
- Palm center is the average of landmarks `0, 5, 9, 13, 17`.
- Uses EMA smoothing to reduce jitter.
- Swipe only triggers when:
  - there are at least `6` samples in history,
  - vertical movement is large enough,
  - horizontal drift stays below the limit,
  - direction is consistent enough,
  - vertical motion dominates the path,
  - the hand is open enough.
- Like only triggers when:
  - the thumb is extended upward,
  - at least `3` of the other `index`, `middle`, `ring`, and `pinky` fingers stay folded,
  - the hand stays inside a small hold radius during the hold,
  - recent motion does not look like a swipe,
  - cooldown has ended.

## Windows Test Checklist
1. After installing dependencies, run:
   ```powershell
   python -c "import cv2, mediapipe, pyautogui, pygetwindow; print('imports ok')"
   ```
2. Run `python app.py` and confirm that the preview window opens.
3. Test with no hand in frame: the overlay should show `NO HAND`.
4. Test `Swipe Up`: TikTok web should move to the next video without repeated spam.
5. Test `Swipe Down`: TikTok web should move back to the previous video without repeated spam.
6. Test a closed hand: the app should not swipe and should ask you to open your palm.
7. Test `Like`: hold a thumbs up for about `0.3s`, then TikTok should receive `L`.
8. Test wrong active window: if another app is active instead of TikTok, the overlay should show `ACTIVE WINDOW IS NOT TIKTOK`.

## Important Notes
- This MVP is optimized for TikTok web on desktop as of `April 16, 2026`.
- The TikTok tab must be the active window and no text input field should be focused.
- `Like` uses the `L` key, based on your current TikTok web behavior. If TikTok changes the shortcut or layout, like may stop working.
- The app only sends OS-level input. It does not read the DOM and cannot confirm whether TikTok actually completed the action.
- If your machine is offline, download the official model once and place it at `models/hand_landmarker.task` before running the app.

## Current Limitations
- Thresholds are tuned for a basic laptop webcam demo and do not self-calibrate for each camera or lighting setup.
- Detection is optimized for one person, one hand, and a moderate distance from the webcam.
- `Like` depends on the `L` shortcut and on the TikTok tab being focused correctly.

## Next Improvements
1. Add a calibration step so the app can fall back to clicking a calibrated `Like` position when `L` is no longer reliable.
2. Add a safer active-window assist, such as a user prompt or confirmation hotkey before sending input.
3. Record confidence telemetry and debug timelines to tune thresholds across more webcams, camera angles, and lighting conditions.
