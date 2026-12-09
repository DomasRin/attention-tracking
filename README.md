# Gaze-Guided Item Identification

Local webcam-based item identification built with Python, [EyeTrax](https://github.com/ck-zhang/EyeTrax), and a trained YOLO model. It uses gaze to select a screen area, then locally detects a **pen**, **spoon**, or **tin can** in that crop.

The application calibrates gaze, shows a small gaze marker and adjustable focus circle over the desktop, and displays the captured crop with detection boxes and confidence scores. It does not divide the screen into zones or export gaze/dwell-time CSVs.

## How it works

1. Calibrate gaze with the on-screen targets and head-pose instructions.
2. The calibrated model predicts the gaze position from one camera, or optionally two.
3. A transparent, click-through overlay shows the gaze marker and focus circle.
4. Use the top-row number keys to adjust the capture area and identify the item under the gaze point.
5. Press **Escape** to exit.

## Requirements

- Python 3.10 or newer
- One webcam (an optional second webcam can improve gaze estimates)
- One primary monitor
- Windows, macOS, or Linux with a graphical desktop
- PySide6 for transparent overlay rendering

## Setup

### macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt`:

```text
eyetrax
opencv-python
numpy
screeninfo
PySide6
pynput
mediapipe
mss
ultralytics
```

## Run

```bash
python attention_tracker.py
```

After calibration, the transparent gaze overlay appears over the desktop. Look at an item on screen and use the **top-row number keys** (not the numpad):

| Key | Action |
| --- | --- |
| **7** (not numpad)| Capture the area around the gaze point and identify the item |
| **8** (not numpad)| Shrink the screenshot area |
| **9** (not numpad)| Enlarge the screenshot area |
| Backtick or tilde (~`) | Recenter gaze |
| **Escape** | Exit |

The focus circle shows the selected capture area. It starts at about 220 × 220 pixels and changes in steps, from 100 × 100 to 1600 × 1600 pixels. Near screen edges, the crop is clipped to the display. The local YOLO model shows confidence-labeled boxes for detected pens, spoons, and tin cans; it does not send images to an online service. The detector predicts bounding boxes, not precise pixel-level silhouettes. Its weights are expected at `ExampleDetect/code/runs/detect/spoon_can_pen-4/weights/best.pt`.

### Optional arguments

Select a different camera (single-camera mode):

```bash
python attention_tracker.py --camera1 1
```

Use two cameras by specifying both indices:

```bash
python attention_tracker.py --camera1 0 --camera2 1
```

## Privacy

- Webcam frames are processed locally.
- Camera frames are not saved.
- Screen crops are processed locally and are not saved.
- No cloud processing or external data transmission is required.

## Platform compatibility

Transparent, always-on-top overlays depend on the operating system and desktop environment.

- **Windows:** Supports transparent, always-on-top windows and click-through behavior.
- **macOS:** May require additional window configuration and permissions.
- **Linux:** Behavior depends on the window manager and display server. X11 generally offers better compatibility than Wayland.

Exclusive fullscreen applications and games may prevent the overlay from appearing above their content.