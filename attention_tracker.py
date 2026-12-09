from __future__ import annotations

import mediapipe as mp
import argparse
import base64
import queue
import threading
import sys
import time
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from eyetrax import GazeEstimator
from screeninfo import get_monitors

from PySide6.QtCore import Qt, QRect
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QWidget, QPushButton, QLabel, QTextEdit, QVBoxLayout
)

from pynput import keyboard


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

GAZE_RADIUS = 12
GAZE_ALPHA = 110

# Calibration settings.
GRID_ROWS = 4
GRID_COLS = 4

LISSAJOUS_DURATION = 8.0

GRID_SETTLE_TIME = 0.25
GRID_SAMPLE_TIME = 0.75

TARGET_MOVE_TIME = 0.35

VALIDATION_SETTLE_TIME = 0.25
VALIDATION_SAMPLE_TIME = 0.85

CALIBRATION_MARGIN = 0.08

# Recenter settings.
RECENTER_SAMPLE_TIME = 1.8
RECENTER_SETTLE_TIME = 0.4

# How quickly the correction moves towards its new value.
# Smaller values create a slower, smoother adjustment.
RECENTER_ADJUSTMENT_SPEED = 0.08

# Minimum valid predictions required for a recenter.
RECENTER_MIN_SAMPLES = 8

# Two-stage gaze indicator.
FOCUS_RADIUS = 110
FOCUS_DEAD_ZONE = 55
FOCUS_FOLLOW_SPEED = 0.07

# Adaptive smoothing. Fast movement uses a higher alpha so the dot catches up.
SMOOTHING_MIN_ALPHA = 0.12
SMOOTHING_MAX_ALPHA = 0.55
SMOOTHING_SPEED_RANGE = 900.0

# Camera agreement.
MAX_CAMERA_DISAGREEMENT = 220.0

# Local object detection. Requires mss and the trained YOLO weights.
INSPECTION_DEFAULT_RADIUS = FOCUS_RADIUS
INSPECTION_MIN_RADIUS = 50
INSPECTION_MAX_RADIUS = 800
INSPECTION_RADIUS_SCALE = 1.25
INSPECTION_SHORTCUT = "7"
INSPECTION_SHRINK_SHORTCUT = "8"
INSPECTION_GROW_SHORTCUT = "9"
INSPECTION_MODEL_PATH = (
    Path(__file__).resolve().parent
    / "ExampleDetect"
    / "code"
    / "runs"
    / "detect"
    / "spoon_can_pen-4"
    / "weights"
    / "best.pt"
)
_inspection_model = None

HEAD_POSE_SETTLE_TIME = 0.5
HEAD_POSE_SAMPLE_TIME = 1.8
HEAD_POSE_TRANSITION_PAUSE = 3

# Keep head movements gentle and comfortable.
HEAD_POSE_INSTRUCTIONS = (
    ("Look straight ahead", "Keep your head in its natural position."),
    ("Turn your head slightly LEFT", "Keep your eyes looking at the centre target."),
    ("Turn your head slightly RIGHT", "Keep your eyes looking at the centre target."),
    ("Tilt your head slightly UP", "Keep your eyes looking at the centre target."),
    ("Tilt your head slightly DOWN", "Keep your eyes looking at the centre target."),
)
# ---------------------------------------------------------
# SCREEN
# ---------------------------------------------------------

def screen_size() -> tuple[int, int, int, int]:

    monitors = get_monitors()

    if not monitors:
        raise RuntimeError("No monitor found")

    primary = next(
        (
            monitor
            for monitor in monitors
            if getattr(monitor, "is_primary", False)
        ),
        monitors[0],
    )

    return (
        primary.width,
        primary.height,
        getattr(primary, "x", 0),
        getattr(primary, "y", 0),
    )


def is_top_row_digit(key, digit):
    return getattr(key, "vk", None) == ord(digit)


# ---------------------------------------------------------
# CALIBRATION WINDOW
# ---------------------------------------------------------

class CalibrationWindow(QWidget):

    def __init__(self, width, height):

        super().__init__()

        self.screen_width = width
        self.screen_height = height

        self.target = None
        self.status = "Preparing calibration..."
        self.cancelled = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
        )

        self.setStyleSheet("background-color: #141414;")

    def set_target(self, x, y, status=None):

        self.target = (int(x), int(y))

        if status is not None:
            self.status = status

        self.update()

    def keyPressEvent(self, event):

        if event.key() == Qt.Key.Key_Escape:
            self.cancelled = True

    def paintEvent(self, event):

        painter = QPainter(self)

        painter.setRenderHint(
            QPainter.RenderHint.Antialiasing
        )

        painter.fillRect(
            self.rect(),
            QColor(20, 20, 24),
        )

        painter.setFont(QFont("Arial", 11))
        painter.setPen(QColor(150, 150, 150))

        painter.drawText(
            QRect(
                0,
                self.screen_height - 55,
                self.screen_width,
                30,
            ),
            Qt.AlignmentFlag.AlignCenter,
            "ESC to cancel calibration.",
        )

        if self.target is not None:

            x, y = self.target

            painter.setPen(
                QPen(QColor(0, 255, 120, 100), 3)
            )

            painter.setBrush(
                QBrush(QColor(0, 255, 120, 35))
            )

            painter.drawEllipse(
                x - 24,
                y - 24,
                48,
                48,
            )

            painter.setPen(
                QPen(QColor(255, 255, 255), 2)
            )

            painter.setBrush(
                QBrush(QColor(0, 255, 120))
            )

            painter.drawEllipse(
                x - 10,
                y - 10,
                20,
                20,
            )

            status_width = min(560, self.screen_width - 24)
            status_height = 58
            status_x = max(
                12,
                min(x - status_width // 2, self.screen_width - status_width - 12),
            )
            status_y = y + 42
            if status_y + status_height > self.screen_height - 40:
                status_y = max(12, y - status_height - 42)

            status_rect = QRect(
                status_x,
                status_y,
                status_width,
                status_height,
            )
        else:
            status_rect = QRect(
                12,
                35,
                self.screen_width - 24,
                58,
            )

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 20, 24, 220))
        painter.drawRoundedRect(status_rect, 8, 8)

        painter.setPen(QColor(230, 230, 230))
        painter.setFont(QFont("Arial", 16))
        painter.drawText(
            status_rect.adjusted(8, 4, -8, -4),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self.status,
        )

        painter.end()


# ---------------------------------------------------------
# CAMERA MANAGEMENT
# ---------------------------------------------------------

def open_cameras(index_1, index_2):

    camera_1 = cv2.VideoCapture(index_1)

    if not camera_1.isOpened():

        camera_1.release()

        raise RuntimeError(
            f"Could not open camera {index_1}"
        )

    camera_1.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if index_2 is None:
        return camera_1, None

    camera_2 = cv2.VideoCapture(index_2)

    if not camera_2.isOpened():

        camera_1.release()
        camera_2.release()

        raise RuntimeError(
            f"Could not open camera {index_2}"
        )

    camera_2.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return camera_1, camera_2


def read_frames(camera_1, camera_2):

    ok_1, frame_1 = camera_1.read()

    if not ok_1:
        frame_1 = None

    if camera_2 is None:
        return frame_1, None

    ok_2, frame_2 = camera_2.read()
    if not ok_2:
        frame_2 = None

    return frame_1, frame_2


# ---------------------------------------------------------
# FEATURE EXTRACTION
# ---------------------------------------------------------

def extract_valid_features(estimator, frame):

    if estimator is None or frame is None:
        return None

    features, blink = estimator.extract_features(frame)

    if features is None or blink:
        return None

    features = np.asarray(features, dtype=float)

    if not np.all(np.isfinite(features)):
        return None

    return features


def predict_from_features(estimator, features):

    if estimator is None or features is None:
        return None

    prediction = estimator.predict(
        np.asarray([features])
    )[0]

    prediction = np.asarray(prediction, dtype=float)

    if not np.all(np.isfinite(prediction)):
        return None

    return prediction


# ---------------------------------------------------------
# FACE LANDMARKS AND HEAD-POSE ESTIMATION
# ---------------------------------------------------------

class FacePoseTracker:

    def __init__(self):

        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "This implementation requires a MediaPipe version "
                "that provides mp.solutions.face_mesh. "
                "Try installing a compatible MediaPipe 0.10.x version."
            )

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Six approximate 3D facial reference points.
        # Their corresponding 2D points are taken from Face Mesh.
        self.model_points = np.array(
            [
                (0.0, 0.0, 0.0),          # Nose tip
                (0.0, -63.0, -12.0),      # Chin
                (-43.0, 32.0, -26.0),     # Left eye corner
                (43.0, 32.0, -26.0),      # Right eye corner
                (-28.0, -28.0, -24.0),    # Left mouth corner
                (28.0, -28.0, -24.0),     # Right mouth corner
            ],
            dtype=np.float64,
        )

        self.landmark_indices = (
            1,
            152,
            33,
            263,
            61,
            291,
        )

    def extract_pose(self, frame):

        if frame is None:
            return None

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark

        image_points = []

        for index in self.landmark_indices:

            landmark = landmarks[index]

            image_points.append(
                (
                    landmark.x * width,
                    landmark.y * height,
                )
            )

        image_points = np.asarray(
            image_points,
            dtype=np.float64,
        )

        focal_length = float(width)

        camera_matrix = np.array(
            [
                [focal_length, 0, width / 2],
                [0, focal_length, height / 2],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )

        distortion = np.zeros(
            (4, 1),
            dtype=np.float64,
        )

        success, rotation_vector, translation_vector = (
            cv2.solvePnP(
                self.model_points,
                image_points,
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        )

        if not success:
            return None

        rotation_matrix, _ = cv2.Rodrigues(
            rotation_vector
        )

        sy = np.sqrt(
            rotation_matrix[0, 0] ** 2
            + rotation_matrix[1, 0] ** 2
        )

        singular = sy < 1e-6

        if not singular:

            pitch = np.arctan2(
                rotation_matrix[2, 1],
                rotation_matrix[2, 2],
            )

            yaw = np.arctan2(
                -rotation_matrix[2, 0],
                sy,
            )

            roll = np.arctan2(
                rotation_matrix[1, 0],
                rotation_matrix[0, 0],
            )

        else:

            pitch = np.arctan2(
                -rotation_matrix[1, 2],
                rotation_matrix[1, 1],
            )

            yaw = np.arctan2(
                -rotation_matrix[2, 0],
                sy,
            )

            roll = 0.0

        # Scale angles to roughly comparable feature magnitudes.
        # 45 degrees corresponds to a value of 1.
        # Add coarse face position and apparent size. These help the model
        # distinguish eye rotation from the face moving closer or sideways.
        nose_x = (image_points[0, 0] / max(width, 1) - 0.5) * 2.0
        nose_y = (image_points[0, 1] / max(height, 1) - 0.5) * 2.0
        eye_span = np.linalg.norm(image_points[2] - image_points[3])
        face_scale = eye_span / max(width, 1)

        pose = np.array(
            [
                pitch / np.deg2rad(45.0),
                yaw / np.deg2rad(45.0),
                roll / np.deg2rad(45.0),
                nose_x,
                nose_y,
                face_scale,
            ],
            dtype=float,
        )

        if not np.all(np.isfinite(pose)):
            return None

        return pose

    def close(self):

        if self.face_mesh is not None:
            self.face_mesh.close()


# ---------------------------------------------------------
# HEAD-POSE-AWARE EYETRAX ESTIMATOR
# ---------------------------------------------------------

class HeadPoseAwareEstimator:

    def __init__(self):

        self.gaze_estimator = GazeEstimator()
        self.face_tracker = FacePoseTracker()

    def extract_features(self, frame):

        eye_features, blink = (
            self.gaze_estimator.extract_features(frame)
        )

        if eye_features is None or blink:
            return None, blink

        head_pose = self.face_tracker.extract_pose(frame)

        if head_pose is None:
            return None, blink

        eye_features = np.asarray(
            eye_features,
            dtype=float,
        ).reshape(-1)

        combined_features = np.concatenate(
            [
                eye_features,
                head_pose,
            ]
        )

        if not np.all(np.isfinite(combined_features)):
            return None, blink

        return combined_features, blink

    def train(self, X, y):

        self.gaze_estimator.train(X, y)

    def predict(self, X):

        return self.gaze_estimator.predict(X)

    def close(self):
        self.face_tracker.close()

# ---------------------------------------------------------
# CALIBRATION HELPERS
# ---------------------------------------------------------

def grid_points(width, height):

    xs = np.linspace(
        CALIBRATION_MARGIN,
        1.0 - CALIBRATION_MARGIN,
        GRID_COLS,
    )

    ys = np.linspace(
        CALIBRATION_MARGIN,
        1.0 - CALIBRATION_MARGIN,
        GRID_ROWS,
    )

    points = []

    for row, y in enumerate(ys):

        row_xs = xs if row % 2 == 0 else xs[::-1]

        for x in row_xs:

            points.append(
                (
                    int(x * width),
                    int(y * height),
                )
            )

    return points


def animate_target(
    app,
    window,
    camera_1,
    camera_2,
    start,
    end,
    duration,
):

    start_time = time.perf_counter()

    while True:

        if window.cancelled:
            raise KeyboardInterrupt("Calibration cancelled")

        elapsed = time.perf_counter() - start_time

        progress = min(elapsed / duration, 1.0)
        progress = progress * progress * (3 - 2 * progress)

        x = start[0] + (end[0] - start[0]) * progress
        y = start[1] + (end[1] - start[1]) * progress

        window.set_target(x, y)
        app.processEvents()

        read_frames(camera_1, camera_2)

        if elapsed >= duration:
            break


def collect_calibration_sample(
    estimator_1,
    estimator_2,
    frame_1,
    frame_2,
    target,
    features_1,
    targets_1,
    features_2,
    targets_2,
):

    feature_1 = extract_valid_features(
        estimator_1,
        frame_1,
    )

    feature_2 = extract_valid_features(
        estimator_2,
        frame_2,
    )

    if feature_1 is not None:
        features_1.append(feature_1)
        targets_1.append(target)

    if feature_2 is not None:
        features_2.append(feature_2)
        targets_2.append(target)


# ---------------------------------------------------------
# CAMERA CALIBRATION
# ---------------------------------------------------------

def calibrate_cameras(
    app,
    window,
    camera_1,
    camera_2,
    estimator_1,
    estimator_2,
    width,
    height,
):

    features_1 = []
    targets_1 = []

    features_2 = []
    targets_2 = []

    print("\nStarting calibration...")
    print("Follow the moving green target.")

    # Phase 1: Lissajous movement.

    print("\nPhase 1: Moving-target calibration")

    start_time = time.perf_counter()

    while True:

        if window.cancelled:
            raise KeyboardInterrupt("Calibration cancelled")

        elapsed = time.perf_counter() - start_time

        if elapsed >= LISSAJOUS_DURATION:
            break

        progress = elapsed / LISSAJOUS_DURATION
        angle = progress * 2 * np.pi

        x = width / 2 + width * 0.38 * np.sin(3 * angle)
        y = height / 2 + height * 0.38 * np.sin(2 * angle)

        target = (int(x), int(y))

        window.set_target(
            x,
            y,
            "Phase 1/2: Follow the moving target",
        )

        app.processEvents()

        frame_1, frame_2 = read_frames(
            camera_1,
            camera_2,
        )

        collect_calibration_sample(
            estimator_1,
            estimator_2,
            frame_1,
            frame_2,
            target,
            features_1,
            targets_1,
            features_2,
            targets_2,
        )

    # Phase 2: Dense stationary grid.

    print("\nPhase 2: Dense grid calibration")

    points = grid_points(width, height)

    previous_target = (
        width // 2,
        height // 2,
    )

    for index, target in enumerate(points):

        if window.cancelled:
            raise KeyboardInterrupt("Calibration cancelled")

        print(
            f"Calibration point {index + 1}/{len(points)}"
        )

        animate_target(
            app,
            window,
            camera_1,
            camera_2,
            previous_target,
            target,
            TARGET_MOVE_TIME,
        )

        window.set_target(
            *target,
            status=(
                f"Phase 2/2: Grid calibration "
                f"({index + 1}/{len(points)})"
            ),
        )

        settle_start = time.perf_counter()

        while (
            time.perf_counter() - settle_start
            < GRID_SETTLE_TIME
        ):

            if window.cancelled:
                raise KeyboardInterrupt("Calibration cancelled")

            read_frames(camera_1, camera_2)
            app.processEvents()

        sample_start = time.perf_counter()

        while (
            time.perf_counter() - sample_start
            < GRID_SAMPLE_TIME
        ):

            if window.cancelled:
                raise KeyboardInterrupt("Calibration cancelled")

            frame_1, frame_2 = read_frames(
                camera_1,
                camera_2,
            )

            collect_calibration_sample(
                estimator_1,
                estimator_2,
                frame_1,
                frame_2,
                target,
                features_1,
                targets_1,
                features_2,
                targets_2,
            )

            app.processEvents()

        previous_target = target
    calibrate_head_pose(
        app,
        window,
        camera_1,
        camera_2,
        estimator_1,
        estimator_2,
        width,
        height,
        features_1,
        targets_1,
        features_2,
        targets_2,
    )
    if len(features_1) < 20:
        raise RuntimeError(
            f"Camera 1 collected only {len(features_1)} valid samples."
        )

    if estimator_2 is not None and len(features_2) < 20:
        raise RuntimeError(
            f"Camera 2 collected only {len(features_2)} valid samples."
        )

    print("\nTraining camera 1 model...")

    estimator_1.train(
        np.asarray(features_1),
        np.asarray(targets_1),
    )

    if estimator_2 is not None:
        print("Training camera 2 model...")

        estimator_2.train(
            np.asarray(features_2),
            np.asarray(targets_2),
        )

    print("\nCalibration complete.")
    print(f"Camera 1 samples: {len(features_1)}")
    if estimator_2 is not None:
        print(f"Camera 2 samples: {len(features_2)}")

    return (
        len(features_1),
        len(features_2),
    )


# ---------------------------------------------------------
# HEAD-POSE CALIBRATION
# ---------------------------------------------------------

def calibrate_head_pose(
    app,
    window,
    camera_1,
    camera_2,
    estimator_1,
    estimator_2,
    width,
    height,
    features_1,
    targets_1,
    features_2,
    targets_2,
):

    centre = (
        width // 2,
        height // 2,
    )

    print("\nStarting head-pose calibration.")
    print("Keep your eyes on the centre target.")
    print("Move your head gently when instructed.")

    for index, instruction in enumerate(
        HEAD_POSE_INSTRUCTIONS
    ):

        title, description = instruction

        if window.cancelled:
            raise KeyboardInterrupt(
                "Head-pose calibration cancelled"
            )

        window.set_target(
            *centre,
            status=(
                f"Head-pose calibration "
                f"({index + 1}/{len(HEAD_POSE_INSTRUCTIONS)}): "
                f"{title}\n{description}"
            ),
        )

        app.processEvents()

        print(f"\n{title}")
        print(description)

        # Give the user time to move their head.
        settle_start = time.perf_counter()

        while (
            time.perf_counter() - settle_start
            < HEAD_POSE_SETTLE_TIME
        ):

            if window.cancelled:
                raise KeyboardInterrupt(
                    "Head-pose calibration cancelled"
                )

            read_frames(camera_1, camera_2)
            app.processEvents()

        # Collect samples while the eyes remain on the centre.
        sample_start = time.perf_counter()

        while (
            time.perf_counter() - sample_start
            < HEAD_POSE_SAMPLE_TIME
        ):

            if window.cancelled:
                raise KeyboardInterrupt(
                    "Head-pose calibration cancelled"
                )

            frame_1, frame_2 = read_frames(
                camera_1,
                camera_2,
            )

            collect_calibration_sample(
                estimator_1,
                estimator_2,
                frame_1,
                frame_2,
                centre,
                features_1,
                targets_1,
                features_2,
                targets_2,
            )

            app.processEvents()

        if index < len(HEAD_POSE_INSTRUCTIONS) - 1:
            for seconds_left in range(
                HEAD_POSE_TRANSITION_PAUSE,
                0,
                -1,
            ):
                if window.cancelled:
                    raise KeyboardInterrupt(
                        "Head-pose calibration cancelled"
                    )

                window.set_target(
                    *centre,
                    status=(
                        "Relax your head. Next movement in "
                        f"{seconds_left} second(s)."
                    ),
                )
                app.processEvents()
                pause_start = time.perf_counter()

                while time.perf_counter() - pause_start < 1.0:
                    if window.cancelled:
                        raise KeyboardInterrupt(
                            "Head-pose calibration cancelled"
                        )

                    read_frames(camera_1, camera_2)
                    app.processEvents()

    print("\nHead-pose calibration complete.")

# ---------------------------------------------------------
# CALIBRATION VALIDATION
# ---------------------------------------------------------

def validation_points(width, height):

    positions = (
        (0.50, 0.50),
        (0.50, 0.17),
        (0.50, 0.83),
        (0.17, 0.50),
        (0.83, 0.50),
    )

    return [
        (int(x * width), int(y * height))
        for x, y in positions
    ]


def validate_cameras(
    app,
    window,
    camera_1,
    camera_2,
    estimator_1,
    estimator_2,
    width,
    height,
):

    print("\nStarting camera validation.")

    all_errors = [[], []]

    estimators = (
        estimator_1,
        estimator_2,
    )

    points = validation_points(width, height)

    for index, target in enumerate(points):

        if window.cancelled:
            raise KeyboardInterrupt("Validation cancelled")

        window.set_target(
            *target,
            status=(
                f"Validation: Look at target "
                f"({index + 1}/{len(points)})"
            ),
        )

        app.processEvents()

        predictions = [[], []]

        start = time.perf_counter()

        while (
            time.perf_counter() - start
            < VALIDATION_SETTLE_TIME
        ):

            read_frames(camera_1, camera_2)
            app.processEvents()

        start = time.perf_counter()

        while (
            time.perf_counter() - start
            < VALIDATION_SAMPLE_TIME
        ):

            if window.cancelled:
                raise KeyboardInterrupt("Validation cancelled")

            frames = read_frames(camera_1, camera_2)

            for camera_idx in range(2):

                if estimators[camera_idx] is None:
                    continue

                features = extract_valid_features(
                    estimators[camera_idx],
                    frames[camera_idx],
                )

                if features is None:
                    continue

                prediction = predict_from_features(
                    estimators[camera_idx],
                    features,
                )

                if prediction is not None:
                    predictions[camera_idx].append(
                        prediction
                    )

            app.processEvents()

        for camera_idx in range(2):

            if estimators[camera_idx] is None:
                continue

            if not predictions[camera_idx]:
                continue

            median_prediction = np.median(
                np.asarray(predictions[camera_idx]),
                axis=0,
            )

            error = np.linalg.norm(
                median_prediction - np.asarray(target)
            )

            all_errors[camera_idx].append(float(error))

    mean_errors = [
        float(np.mean(errors)) if errors else float("inf")
        for errors in all_errors
    ]

    inverse_errors = [
        (
            1.0 / max(error, 1.0)
            if np.isfinite(error)
            else 0.0
        )
        for error in mean_errors
    ]

    total = sum(inverse_errors)

    if estimator_2 is None:
        weights = [1.0, 0.0]
    elif total > 0:
        weights = [value / total for value in inverse_errors]
    else:
        weights = [0.5, 0.5]

    print("\nValidation results:")

    for index, error in enumerate(mean_errors):

        if estimators[index] is None:
            continue

        error_text = (
            f"{error:.1f} pixels"
            if np.isfinite(error)
            else "Unavailable"
        )

        print(
            f"Camera {index + 1}: "
            f"{error_text}, "
            f"fusion weight: {weights[index]:.3f}"
        )

    return mean_errors, weights


# ---------------------------------------------------------
# TRANSPARENT DESKTOP OVERLAY
# ---------------------------------------------------------

class GazeOverlay(QWidget):

    def __init__(
        self,
        width,
        height,
        x=0,
        y=0,
    ):

        super().__init__()

        self.gaze_point = None
        self.focus_point = None
        self.confidence = "LOW"
        self.focus_radius = INSPECTION_DEFAULT_RADIUS

        self.setGeometry(
            x,
            y,
            width,
            height,
        )

        self.setAttribute(
            Qt.WidgetAttribute.WA_TranslucentBackground
        )

        self.setAttribute(
            Qt.WidgetAttribute.WA_ShowWithoutActivating
        )

        self.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )

        self.show()

    def update_gaze(self, x=None, y=None, focus=None, confidence="LOW"):

        if x is None or y is None:
            self.gaze_point = None
        else:
            self.gaze_point = (int(x), int(y))

        self.focus_point = (
            (int(focus[0]), int(focus[1]))
            if focus is not None else None
        )
        self.confidence = confidence
        self.update()

    def set_focus_radius(self, radius):
        self.focus_radius = radius
        self.update()

    def paintEvent(self, event):

        painter = QPainter(self)

        painter.setRenderHint(
            QPainter.RenderHint.Antialiasing
        )

        if self.focus_point is not None:
            fx, fy = self.focus_point
            painter.setPen(QPen(QColor(0, 220, 120, 150), 2))
            painter.setBrush(QBrush(QColor(0, 220, 120, 22)))
            painter.drawEllipse(
                fx - self.focus_radius, fy - self.focus_radius,
                self.focus_radius * 2, self.focus_radius * 2,
            )

        if self.gaze_point is not None:
            x, y = self.gaze_point

            painter.setPen(QPen(QColor(0, 255, 100, 100), 2))
            painter.setBrush(QBrush(QColor(0, 255, 100, 35)))
            painter.drawEllipse(
                x - GAZE_RADIUS - 3,
                y - GAZE_RADIUS - 3,
                (GAZE_RADIUS + 3) * 2,
                (GAZE_RADIUS + 3) * 2,
            )

            painter.setPen(QPen(QColor(0, 255, 100, 190), 1))
            painter.setBrush(QBrush(QColor(0, 255, 100, GAZE_ALPHA)))
            painter.drawEllipse(
                x - GAZE_RADIUS, y - GAZE_RADIUS,
                GAZE_RADIUS * 2, GAZE_RADIUS * 2,
            )

            confidence_color = {
                "HIGH": QColor(0, 255, 120),
                "MEDIUM": QColor(255, 190, 0),
                "LOW": QColor(255, 70, 70),
            }.get(self.confidence, QColor(255, 70, 70))
            painter.setPen(QPen(confidence_color, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(x - 20, y - 20, 40, 40)

        painter.end()


# ---------------------------------------------------------
# GAZE-BASED SCREEN INSPECTION
# ---------------------------------------------------------

class InspectionWindow(QWidget):

    def __init__(self, text="Inspecting focus area..."):
        super().__init__()
        self.setWindowTitle("Gaze inspection")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.resize(560, 600)
        layout = QVBoxLayout(self)
        heading = QLabel("What you're looking at")
        heading.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.image_label = QLabel("Detection preview will appear here.")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(320, 240)
        self._source_pixmap = None
        self.body = QTextEdit()
        self.body.setReadOnly(True)
        self.body.setPlainText(text)
        layout.addWidget(heading)
        layout.addWidget(self.image_label, stretch=1)
        layout.addWidget(self.body)
        self.show()

    def set_text(self, text):
        self.body.setPlainText(text)

    def set_image(self, image):
        if image is None:
            self._source_pixmap = None
            self.image_label.clear()
            self.image_label.setText("No preview available.")
            return

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb_image.shape
        qt_image = QImage(
            rgb_image.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888,
        ).copy()
        self._source_pixmap = QPixmap.fromImage(qt_image)
        self._update_image()

    def _update_image(self):
        if self._source_pixmap is not None:
            self.image_label.setPixmap(
                self._source_pixmap.scaled(
                    self.image_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_image()


def capture_focus_region(screen_x, screen_y, screen_width, screen_height,
                         focus_x, focus_y, radius):
    """Capture only a bounded region of the primary display around focus."""
    try:99987
        import mss
    except ImportError as exc:
        raise RuntimeError("Install mss with: pip install mss") from exc

    left = max(screen_x, screen_x + int(focus_x) - radius)
    top = max(screen_y, screen_y + int(focus_y) - radius)
    right = min(screen_x + screen_width, screen_x + int(focus_x) + radius)
    bottom = min(screen_y + screen_height, screen_y + int(focus_y) + radius)

    if right <= left or bottom <= top:
        raise RuntimeError("The focus region is outside the primary display.")

    with mss.mss() as screen_capture:
        shot = screen_capture.grab({
            "left": left,
            "top": top,
            "width": right - left,
            "height": bottom - top,
        })

    image = np.asarray(shot)
    image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    ok, encoded = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 88]
    )
    if not ok:
        raise RuntimeError("Could not encode the screen capture.")

    return base64.b64encode(encoded.tobytes()).decode("ascii")


def detect_objects_locally(image_base64):
    """Run the trained three-class YOLO model on a captured screen crop."""
    global _inspection_model

    if not INSPECTION_MODEL_PATH.is_file():
        raise RuntimeError(
            "The trained object-detection weights were not found at "
            + str(INSPECTION_MODEL_PATH)
            + ". Keep the ExampleDetect folder beside attention_tracker.py."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Object detection requires Ultralytics. Install project dependencies "
            "with: python -m pip install -r requirements.txt"
        ) from exc

    if _inspection_model is None:
        _inspection_model = YOLO(str(INSPECTION_MODEL_PATH))

    image_bytes = base64.b64decode(image_base64)
    image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise RuntimeError("Could not decode the captured screen image.")

    result = _inspection_model.predict(
        source=image,
        imgsz=640,
        conf=0.25,
        device="cpu",
        verbose=False,
    )[0]
    annotated_image = result.plot(
        conf=True,
        labels=True,
        boxes=True,
    )
    if result.boxes is None or len(result.boxes) == 0:
        return (
            "No pen, spoon, or tin can detected in the focused screen area.",
            annotated_image,
        )

    detections = []
    for class_id, confidence in zip(
        result.boxes.cls.tolist(),
        result.boxes.conf.tolist(),
    ):
        label = result.names[int(class_id)]
        if label == "can":
            label = "tin can"
        detections.append(f"{label} (confidence {confidence:.0%})")

    return "Detected: " + ", ".join(detections), annotated_image


# ---------------------------------------------------------
# RECENTER TARGET WINDOW
# ---------------------------------------------------------

class RecenterWindow(QWidget):

    def __init__(
        self,
        width,
        height,
        screen_x,
        screen_y,
    ):

        super().__init__()

        self.screen_width = width
        self.screen_height = height

        self.status = "Look at the centre target and hold your gaze."

        self.setGeometry(
            screen_x,
            screen_y,
            width,
            height,
        )

        self.setAttribute(
            Qt.WidgetAttribute.WA_TranslucentBackground
        )

        self.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )

    def set_status(self, status):

        self.status = status
        self.update()

    def paintEvent(self, event):

        painter = QPainter(self)

        painter.setRenderHint(
            QPainter.RenderHint.Antialiasing
        )

        # A subtle dark veil keeps the target visible over other apps.
        painter.fillRect(
            self.rect(),
            QColor(0, 0, 0, 65),
        )

        painter.setPen(QColor(255, 255, 255))
        painter.setFont(QFont("Arial", 18))

        painter.drawText(
            QRect(
                0,
                35,
                self.screen_width,
                45,
            ),
            Qt.AlignmentFlag.AlignCenter,
            self.status,
        )

        cx = self.screen_width // 2
        cy = self.screen_height // 2

        painter.setPen(
            QPen(QColor(0, 255, 120, 100), 3)
        )

        painter.setBrush(
            QBrush(QColor(0, 255, 120, 35))
        )

        painter.drawEllipse(
            cx - 28,
            cy - 28,
            56,
            56,
        )

        painter.setPen(
            QPen(QColor(255, 255, 255), 2)
        )

        painter.setBrush(
            QBrush(QColor(0, 255, 120))
        )

        painter.drawEllipse(
            cx - 10,
            cy - 10,
            20,
            20,
        )

        painter.end()


# ---------------------------------------------------------
# RECENTER BUTTON
# ---------------------------------------------------------

class RecenterButton(QWidget):

    def __init__(
        self,
        screen_width,
        screen_x,
        screen_y,
        request_event,
    ):

        super().__init__()

        self.request_event = request_event

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )

        self.setAttribute(
            Qt.WidgetAttribute.WA_ShowWithoutActivating
        )

        self.setFixedSize(112, 38)

        self.setGeometry(
            screen_x + screen_width - 132,
            screen_y + 18,
            112,
            38,
        )

        self.button = QPushButton("Recenter", self)

        self.button.setGeometry(
            0,
            0,
            112,
            38,
        )

        self.button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )

        self.button.setStyleSheet("""
            QPushButton {
                background-color: rgba(20, 35, 30, 225);
                color: white;
                border: 1px solid rgba(0, 255, 120, 180);
                border-radius: 8px;
                font-size: 13px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: rgba(0, 120, 65, 235);
            }

            QPushButton:pressed {
                background-color: rgba(0, 80, 45, 235);
            }
        """)

        self.button.clicked.connect(
            self.request_recenter
        )

        self.show()

    def request_recenter(self):

        self.request_event.set()


# ---------------------------------------------------------
# CAMERA PREDICTION FUSION
# ---------------------------------------------------------

def combine_predictions(point_1, point_2, weights):
    """Return fused point plus a simple confidence label."""
    if point_1 is not None and point_2 is not None:
        disagreement = float(np.linalg.norm(point_1 - point_2))
        if disagreement > MAX_CAMERA_DISAGREEMENT:
            best = 0 if weights[0] >= weights[1] else 1
            return (point_1 if best == 0 else point_2).copy(), "LOW", disagreement

        points = (point_1, point_2)
        active = np.asarray(weights, dtype=float)
        if active.sum() <= 0:
            active = np.array([0.5, 0.5])
        else:
            active = active / active.sum()
        return points[0] * active[0] + points[1] * active[1], "HIGH", disagreement

    if point_1 is not None:
        return point_1.copy(), "MEDIUM", None
    if point_2 is not None:
        return point_2.copy(), "MEDIUM", None
    return None, "LOW", None


def adaptive_alpha(previous, current, dt):
    if previous is None:
        return 1.0
    speed = float(np.linalg.norm(current - previous) / max(dt, 1e-3))
    amount = min(speed / SMOOTHING_SPEED_RANGE, 1.0)
    return SMOOTHING_MIN_ALPHA + (
        SMOOTHING_MAX_ALPHA - SMOOTHING_MIN_ALPHA
    ) * amount


def update_focus_anchor(anchor, gaze):
    if gaze is None:
        return anchor
    if anchor is None:
        return gaze.copy()
    distance = float(np.linalg.norm(gaze - anchor))
    if distance > FOCUS_DEAD_ZONE:
        anchor += FOCUS_FOLLOW_SPEED * (gaze - anchor)
    return anchor


# ---------------------------------------------------------
# RECENTERING PROCESS
# ---------------------------------------------------------

def perform_recenter(
    app,
    camera_1,
    camera_2,
    estimator_1,
    estimator_2,
    weights,
    width,
    height,
    screen_x,
    screen_y,
    stop_event,
):

    print("\nRecenter requested.")

    recenter_window = RecenterWindow(
        width,
        height,
        screen_x,
        screen_y,
    )

    recenter_window.show()
    app.processEvents()

    estimators = (
        estimator_1,
        estimator_2,
    )

    samples = []

    try:

        # Initial settling period.
        recenter_window.set_status(
            "Look at the centre target. Keep your head comfortable and steady."
        )

        settle_start = time.perf_counter()

        while (
            time.perf_counter() - settle_start
            < RECENTER_SETTLE_TIME
        ):

            if stop_event.is_set():
                return None

            read_frames(camera_1, camera_2)
            app.processEvents()

        # Collect raw predictions without applying the old offset.
        recenter_window.set_status(
            "Hold your gaze on the target..."
        )

        sample_start = time.perf_counter()

        while (
            time.perf_counter() - sample_start
            < RECENTER_SAMPLE_TIME
        ):

            if stop_event.is_set():
                return None

            frame_1, frame_2 = read_frames(
                camera_1,
                camera_2,
            )

            features_1 = extract_valid_features(
                estimator_1,
                frame_1,
            )

            features_2 = extract_valid_features(
                estimator_2,
                frame_2,
            )

            point_1 = predict_from_features(
                estimator_1,
                features_1,
            )

            point_2 = predict_from_features(
                estimator_2,
                features_2,
            )

            combined, confidence, _ = combine_predictions(
                point_1,
                point_2,
                weights,
            )

            if combined is not None and confidence != "LOW":
                samples.append(combined)

            app.processEvents()

        if len(samples) < RECENTER_MIN_SAMPLES:

            recenter_window.set_status(
                "Not enough valid eye samples. Recenter cancelled."
            )

            print(
                f"Recenter cancelled: only {len(samples)} valid samples."
            )

            time.sleep(0.7)

            return None

        # Use the median to reduce outlier influence.
        median_prediction = np.median(
            np.asarray(samples),
            axis=0,
        )

        target = np.asarray(
            [
                width / 2,
                height / 2,
            ],
            dtype=float,
        )

        new_offset = target - median_prediction

        recenter_window.set_status(
            "Recenter complete!"
        )

        print(
            "Recenter offset calculated: "
            f"x={new_offset[0]:.1f}, "
            f"y={new_offset[1]:.1f}"
        )

        time.sleep(0.5)

        return new_offset

    finally:

        recenter_window.close()
        app.processEvents()


# ---------------------------------------------------------
# MAIN TRACKING LOOP
# ---------------------------------------------------------

def track(
    camera_index_1,
    camera_index_2,
):

    width, height, screen_x, screen_y = screen_size()

    app = (
        QApplication.instance()
        or QApplication(sys.argv)
    )

    app.setQuitOnLastWindowClosed(False)

    estimator_1 = HeadPoseAwareEstimator()
    estimator_2 = (
        HeadPoseAwareEstimator()
        if camera_index_2 is not None
        else None
    )

    estimators = (
        estimator_1,
        estimator_2,
    )

    camera_1 = None
    camera_2 = None

    calibration_window = None
    validation_window = None
    overlay = None
    recenter_button = None

    listener = None

    try:

        camera_1, camera_2 = open_cameras(
            camera_index_1,
            camera_index_2,
        )

        # Initial calibration.
        calibration_window = CalibrationWindow(
            width,
            height,
        )

        calibration_window.setGeometry(
            screen_x,
            screen_y,
            width,
            height,
        )

        calibration_window.showFullScreen()
        calibration_window.activateWindow()

        app.processEvents()

        calibrate_cameras(
            app,
            calibration_window,
            camera_1,
            camera_2,
            estimator_1,
            estimator_2,
            width,
            height,
        )

        calibration_window.close()
        calibration_window = None

        # Validation.
        validation_window = CalibrationWindow(
            width,
            height,
        )

        validation_window.setGeometry(
            screen_x,
            screen_y,
            width,
            height,
        )

        validation_window.showFullScreen()
        validation_window.activateWindow()

        app.processEvents()

        _, weights = validate_cameras(
            app,
            validation_window,
            camera_1,
            camera_2,
            estimator_1,
            estimator_2,
            width,
            height,
        )

        validation_window.close()
        validation_window = None

        # Start the tracking overlay.
        overlay = GazeOverlay(
            width,
            height,
            screen_x,
            screen_y,
        )
        inspection_radius = INSPECTION_DEFAULT_RADIUS
        overlay.set_focus_radius(inspection_radius)

        smoothed_display = None
        focus_anchor = None
        last_measurement = None
        last_measurement_time = None
        inspection_event = Event()
        inspection_shrink_event = Event()
        inspection_grow_event = Event()
        inspection_results = queue.Queue()
        inspection_thread = None
        inspection_window = None

        # Current and desired recenter corrections.
        correction_offset = np.zeros(2, dtype=float)
        desired_offset = np.zeros(2, dtype=float)

        stop_event = Event()
        recenter_event = Event()

        # Create the clickable control.
        recenter_button = RecenterButton(
            width,
            screen_x,
            screen_y,
            recenter_event,
        )

        # Global keyboard controls.
        def on_press(key):

            if key == keyboard.Key.esc:
                stop_event.set()
                return False

            # Physical key below Escape:
            # backtick without Shift, tilde with Shift.
            try:
                if key.char in ("`", "~"):
                    recenter_event.set()
            except AttributeError:
                pass

            if is_top_row_digit(key, INSPECTION_SHORTCUT):
                inspection_event.set()
            elif is_top_row_digit(key, INSPECTION_SHRINK_SHORTCUT):
                inspection_shrink_event.set()
            elif is_top_row_digit(key, INSPECTION_GROW_SHORTCUT):
                inspection_grow_event.set()

        listener = keyboard.Listener(
            on_press=on_press,
            daemon=True,
        )

        listener.start()

        print("\nGaze-guided item identification ready.")
        print("Press ESC to finish.")
        print("Press ` or ~ to recenter.")
        print("You can also click the Recenter button.")
        print("Press 7 (top number row) to detect a pen, spoon, or tin can.")
        print("Press 8 to shrink or 9 to enlarge the screenshot area (top number row; not numpad).")

        try:

            while not stop_event.is_set():

                radius_changed = False

                if inspection_shrink_event.is_set():
                    inspection_shrink_event.clear()
                    smaller_radius = max(
                        INSPECTION_MIN_RADIUS,
                        int(inspection_radius / INSPECTION_RADIUS_SCALE),
                    )
                    radius_changed = smaller_radius != inspection_radius
                    inspection_radius = smaller_radius

                if inspection_grow_event.is_set():
                    inspection_grow_event.clear()
                    larger_radius = min(
                        INSPECTION_MAX_RADIUS,
                        int(inspection_radius * INSPECTION_RADIUS_SCALE),
                    )
                    radius_changed = radius_changed or larger_radius != inspection_radius
                    inspection_radius = larger_radius

                if radius_changed:
                    overlay.set_focus_radius(inspection_radius)
                    print(
                        f"Screenshot area: approximately "
                        f"{inspection_radius * 2} x {inspection_radius * 2} pixels."
                    )

                # -----------------------------------------
                # CHECK FOR RECENTER REQUEST
                # -----------------------------------------

                if recenter_event.is_set():

                    recenter_event.clear()

                    # Reset gaze smoothing after recentering.
                    smoothed_display = None
                    last_measurement = None
                    last_measurement_time = None

                    overlay.update_gaze(None, focus=focus_anchor, confidence="LOW")

                    new_offset = perform_recenter(
                        app,
                        camera_1,
                        camera_2,
                        estimator_1,
                        estimator_2,
                        weights,
                        width,
                        height,
                        screen_x,
                        screen_y,
                        stop_event,
                    )

                    if new_offset is not None:

                        desired_offset = new_offset.copy()

                        print(
                            "New recenter correction accepted."
                        )

                    else:

                        print(
                            "Existing recenter correction retained."
                        )

                    last_measurement = None
                    last_measurement_time = None

                    continue

                # -----------------------------------------
                # CHECK FOR GAZE-BASED INSPECTION REQUEST
                # -----------------------------------------
                if inspection_event.is_set():
                    inspection_event.clear()
                    inspection_point = (
                        focus_anchor if focus_anchor is not None else smoothed_display
                    )
                    if inspection_point is None:
                        inspection_results.put(("error", "No reliable gaze position yet. Look at the screen and try again."))
                    elif inspection_thread is not None and inspection_thread.is_alive():
                        inspection_results.put(("error", "An inspection is already running."))
                    else:
                        try:
                            overlay.hide()
                            if recenter_button is not None:
                                recenter_button.hide()
                            app.processEvents()
                            time.sleep(0.12)
                            image_b64 = capture_focus_region(
                                screen_x, screen_y, width, height,
                                inspection_point[0], inspection_point[1],
                                inspection_radius,
                            )
                            overlay.show()
                            if recenter_button is not None:
                                recenter_button.show()

                            inspection_window = InspectionWindow(
                                "Image captured. Running the local object detector..."
                            )

                            def inspection_worker(payload=image_b64):
                                try:
                                    result_text, annotated_image = detect_objects_locally(payload)
                                    inspection_results.put(
                                        ("success", result_text, annotated_image)
                                    )
                                except Exception as exc:
                                    inspection_results.put(("error", str(exc)))

                            inspection_thread = threading.Thread(
                                target=inspection_worker,
                                daemon=True,
                            )
                            inspection_thread.start()
                        except Exception as exc:
                            overlay.show()
                            if recenter_button is not None:
                                recenter_button.show()
                            inspection_results.put(("error", str(exc)))

                # Show completed inspection results without blocking tracking.
                try:
                    while True:
                        result_kind, result_text, *result_images = inspection_results.get_nowait()
                        if inspection_window is None:
                            inspection_window = InspectionWindow(result_text)
                        else:
                            inspection_window.set_text(result_text)
                            inspection_window.show()
                        inspection_window.set_image(
                            result_images[0] if result_images else None
                        )
                except queue.Empty:
                    pass

                frame_1, frame_2 = read_frames(
                    camera_1,
                    camera_2,
                )

                now = time.perf_counter()

                features_1 = extract_valid_features(
                    estimator_1,
                    frame_1,
                )

                features_2 = extract_valid_features(
                    estimator_2,
                    frame_2,
                )

                point_1 = predict_from_features(
                    estimator_1,
                    features_1,
                )

                point_2 = predict_from_features(
                    estimator_2,
                    features_2,
                )

                combined, confidence, _ = combine_predictions(
                    point_1,
                    point_2,
                    weights,
                )

                if combined is not None:
                    correction_offset += (
                        RECENTER_ADJUSTMENT_SPEED
                        * (desired_offset - correction_offset)
                    )
                    corrected = combined + correction_offset
                    dt = (now - last_measurement_time) if last_measurement_time else 1.0 / 30.0
                    alpha = adaptive_alpha(last_measurement, corrected, dt)

                    if smoothed_display is None:
                        smoothed_display = corrected.copy()
                    else:
                        display_alpha = max(0.08, min(0.35, alpha * 0.65))
                        smoothed_display = (
                            display_alpha * corrected
                            + (1.0 - display_alpha) * smoothed_display
                        )

                    last_measurement = corrected.copy()
                    last_measurement_time = now
                    focus_anchor = update_focus_anchor(
                        focus_anchor,
                        smoothed_display,
                    )

                    overlay.update_gaze(
                        *smoothed_display,
                        focus=focus_anchor,
                        confidence=confidence,
                    )
                else:
                    smoothed_display = None
                    last_measurement = None
                    last_measurement_time = None
                    overlay.update_gaze(None, focus=focus_anchor, confidence="LOW")

                app.processEvents()

        finally:

            stop_event.set()

            if listener is not None and listener.is_alive():
                listener.stop()
                listener.join(timeout=1.0)

    finally:

        if listener is not None and listener.is_alive():
            listener.stop()
            listener.join(timeout=1.0)

        if calibration_window is not None:
            calibration_window.close()

        if validation_window is not None:
            validation_window.close()

        if recenter_button is not None:
            recenter_button.close()

        if 'inspection_window' in locals() and inspection_window is not None:
            inspection_window.close()

        if overlay is not None:
            overlay.close()

        if camera_1 is not None:
            camera_1.release()

        if camera_2 is not None:
            camera_2.release()

        for estimator in estimators:
            if estimator is not None:
                estimator.close()

        app.processEvents()

        cv2.destroyAllWindows()


# ---------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Gaze-guided local item identification"
    )

    parser.add_argument(
        "--camera1",
        type=int,
        default=0,
        help="First camera index",
    )

    parser.add_argument(
        "--camera2",
        type=int,
        default=None,
        help="Optional second camera index for two-camera tracking",
    )

    args = parser.parse_args()

    if args.camera2 is not None and args.camera1 == args.camera2:
        parser.error(
            "Camera indices must be different."
        )

    try:

        track(
            args.camera1,
            args.camera2,
        )

    except KeyboardInterrupt:

        print("\nItem identification cancelled.")

    except Exception as error:

        print(f"\nError: {error}")
        raise


if __name__ == "__main__":
    main()
