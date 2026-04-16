from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp

from config import AppConfig
from utils import ensure_downloaded_file, mean_point


@dataclass
class HandObservation:
    hand_present: bool
    timestamp: float
    landmarks_norm: list[tuple[float, float, float]] = field(default_factory=list)
    landmarks_px: list[tuple[int, int]] = field(default_factory=list)
    palm_center_norm: tuple[float, float] | None = None
    palm_center_px: tuple[int, int] | None = None
    frame_size: tuple[int, int] = (0, 0)


class HandTracker:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._backend = "solutions" if hasattr(mp, "solutions") else "tasks"
        self._last_landmarks_proto = None
        self._last_landmarks_norm: list[tuple[float, float, float]] = []

        if self._backend == "solutions":
            self._init_solutions_backend()
        else:
            self._init_tasks_backend()

    def process(self, frame_bgr) -> HandObservation:
        timestamp = time.monotonic()
        frame_height, frame_width = frame_bgr.shape[:2]

        if self._backend == "solutions":
            landmarks_norm = self._process_with_solutions(frame_bgr)
        else:
            landmarks_norm = self._process_with_tasks(frame_bgr, timestamp)

        if not landmarks_norm:
            return HandObservation(
                hand_present=False,
                timestamp=timestamp,
                frame_size=(frame_width, frame_height),
            )

        landmarks_px = [
            (int(landmark[0] * frame_width), int(landmark[1] * frame_height))
            for landmark in landmarks_norm
        ]
        palm_points = [
            (landmarks_norm[index][0], landmarks_norm[index][1])
            for index in self.config.palm_landmark_ids
        ]
        palm_center_norm = mean_point(palm_points)
        palm_center_px = (
            int(palm_center_norm[0] * frame_width),
            int(palm_center_norm[1] * frame_height),
        )

        return HandObservation(
            hand_present=True,
            timestamp=timestamp,
            landmarks_norm=landmarks_norm,
            landmarks_px=landmarks_px,
            palm_center_norm=palm_center_norm,
            palm_center_px=palm_center_px,
            frame_size=(frame_width, frame_height),
        )

    def draw_landmarks(self, frame_bgr) -> None:
        if self._backend == "solutions":
            self._draw_landmarks_with_solutions(frame_bgr)
            return

        if not self._last_landmarks_norm:
            return

        frame_height, frame_width = frame_bgr.shape[:2]
        landmark_points = [
            (int(landmark[0] * frame_width), int(landmark[1] * frame_height))
            for landmark in self._last_landmarks_norm
        ]

        for connection in self._hand_connections:
            start_point = landmark_points[connection.start]
            end_point = landmark_points[connection.end]
            cv2.line(frame_bgr, start_point, end_point, (80, 160, 255), 2, cv2.LINE_AA)

        for point in landmark_points:
            cv2.circle(frame_bgr, point, 4, (0, 220, 120), thickness=-1)
            cv2.circle(frame_bgr, point, 6, (10, 10, 10), thickness=1)

    def close(self) -> None:
        if self._backend == "solutions":
            self._hands.close()
        else:
            self._landmarker.close()

    def _init_solutions_backend(self) -> None:
        self._mp_hands = mp.solutions.hands
        self._mp_drawing = mp.solutions.drawing_utils
        self._drawing_styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self.config.mediapipe_max_hands,
            model_complexity=self.config.mediapipe_model_complexity,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

    def _init_tasks_backend(self) -> None:
        model_path = self._ensure_model_asset()
        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=self.config.mediapipe_max_hands,
            min_hand_detection_confidence=self.config.min_detection_confidence,
            min_hand_presence_confidence=self.config.min_tracking_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._hand_connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    def _process_with_solutions(self, frame_bgr) -> list[tuple[float, float, float]]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            self._last_landmarks_proto = None
            self._last_landmarks_norm = []
            return []

        hand_landmarks = results.multi_hand_landmarks[0]
        self._last_landmarks_proto = hand_landmarks
        landmarks_norm = [(landmark.x, landmark.y, landmark.z) for landmark in hand_landmarks.landmark]
        self._last_landmarks_norm = landmarks_norm
        return landmarks_norm

    def _process_with_tasks(
        self, frame_bgr, timestamp: float
    ) -> list[tuple[float, float, float]]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(mp_image, int(timestamp * 1000))

        if not result.hand_landmarks:
            self._last_landmarks_norm = []
            return []

        hand_landmarks = result.hand_landmarks[0]
        landmarks_norm = [(landmark.x, landmark.y, landmark.z) for landmark in hand_landmarks]
        self._last_landmarks_norm = landmarks_norm
        return landmarks_norm

    def _draw_landmarks_with_solutions(self, frame_bgr) -> None:
        if self._last_landmarks_proto is None:
            return

        self._mp_drawing.draw_landmarks(
            frame_bgr,
            self._last_landmarks_proto,
            self._mp_hands.HAND_CONNECTIONS,
            self._drawing_styles.get_default_hand_landmarks_style(),
            self._drawing_styles.get_default_hand_connections_style(),
        )

    def _ensure_model_asset(self) -> Path:
        try:
            return ensure_downloaded_file(
                self.config.hand_landmarker_model_url,
                self.config.hand_landmarker_model_path,
            )
        except Exception as exc:  # pragma: no cover - network or filesystem specific.
            raise RuntimeError(
                "Could not prepare the MediaPipe hand landmarker model. "
                "Check your internet connection or place the model at "
                f"{self.config.hand_landmarker_model_path}."
            ) from exc
