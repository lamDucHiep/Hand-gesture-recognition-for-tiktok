from __future__ import annotations

import time

import cv2

from action_controller import TikTokActionController
from config import AppConfig
from gesture_detector import DetectionResult, GestureDetector
from hand_tracker import HandObservation, HandTracker
from utils import format_seconds


def open_camera(config: AppConfig):
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
    for backend in backends:
        camera = cv2.VideoCapture(config.camera_index, backend)
        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)
            return camera
        camera.release()
    return None


def draw_overlay(
    frame_bgr,
    config: AppConfig,
    observation: HandObservation,
    detection: DetectionResult,
    last_action_message: str,
) -> None:
    line_y = 26
    line_height = config.overlay_line_height
    text_color = (255, 255, 255)
    box_color = (18, 18, 18)

    overlay_lines = [
        (
            f"HAND: {'DETECTED' if observation.hand_present else 'NO HAND'}",
            (0, 200, 0) if observation.hand_present else (0, 0, 255),
        ),
        (f"STATE: {detection.state.upper()}", text_color),
        (f"COOLDOWN: {format_seconds(detection.cooldown_remaining)}", text_color),
        (f"LAST GESTURE: {detection.last_action_text}", text_color),
        (f"LAST ACTION: {last_action_message}", text_color),
        (f"STATUS: {detection.debug_message}", text_color),
        ("TARGET: TikTok web | Swipe Up -> PageDown | Swipe Down -> PageUp | Like -> L", text_color),
        ("EXIT: Press Q or ESC in preview window", text_color),
    ]

    for line_text, color in overlay_lines:
        text_size, _ = cv2.getTextSize(
            line_text, cv2.FONT_HERSHEY_SIMPLEX, config.overlay_font_scale, 1
        )
        cv2.rectangle(
            frame_bgr,
            (8, line_y - 18),
            (18 + text_size[0], line_y + 6),
            box_color,
            thickness=-1,
        )
        cv2.putText(
            frame_bgr,
            line_text,
            (12, line_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            config.overlay_font_scale,
            color,
            1,
            cv2.LINE_AA,
        )
        line_y += line_height

    if observation.palm_center_px is not None:
        cv2.circle(frame_bgr, observation.palm_center_px, 8, (0, 255, 255), thickness=-1)


def main() -> int:
    config = AppConfig()
    camera = open_camera(config)
    if camera is None:
        print("ERROR: Could not open webcam. Check camera permissions or close other apps using the camera.")
        return 1

    tracker = HandTracker(config)
    detector = GestureDetector(config)
    controller = TikTokActionController(config)

    last_action_message = "NO ACTION YET"
    last_action_at = 0.0

    cv2.namedWindow(config.preview_window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            has_frame, frame_bgr = camera.read()
            if not has_frame:
                print("ERROR: Webcam frame read failed. Exiting.")
                break

            frame_bgr = cv2.flip(frame_bgr, 1)
            observation = tracker.process(frame_bgr)
            detection = detector.update(observation)

            if detection.gesture is not None:
                action_result = controller.execute(detection.gesture)
                last_action_message = action_result.message
                last_action_at = time.monotonic()

            if (
                last_action_at > 0.0
                and time.monotonic() - last_action_at > config.overlay_action_display_seconds
            ):
                last_action_message = "WAITING FOR NEXT ACTION"

            tracker.draw_landmarks(frame_bgr)
            draw_overlay(frame_bgr, config, observation, detection, last_action_message)

            cv2.imshow(config.preview_window_name, frame_bgr)
            pressed_key = cv2.waitKey(1) & 0xFF
            if pressed_key in config.exit_keys:
                break
    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
