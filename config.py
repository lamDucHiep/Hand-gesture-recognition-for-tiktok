from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    camera_index: int = 0
    frame_width: int = 960
    frame_height: int = 540
    preview_window_name: str = "TikTok Gesture Controller MVP"
    exit_keys: tuple[int, ...] = (27, ord("q"), ord("Q"))

    mediapipe_max_hands: int = 1
    mediapipe_model_complexity: int = 0
    min_detection_confidence: float = 0.65
    min_tracking_confidence: float = 0.55
    palm_landmark_ids: tuple[int, ...] = (0, 5, 9, 13, 17)
    hand_landmarker_model_path: Path = Path("models/hand_landmarker.task")
    hand_landmarker_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )

    ema_alpha: float = 0.35
    history_window_seconds: float = 0.55
    lost_hand_reset_frames: int = 4

    min_history_samples: int = 6
    swipe_min_duration: float = 0.10
    swipe_max_duration: float = 0.90
    swipe_min_distance_y: float = 0.14
    swipe_max_distance_x: float = 0.14
    swipe_direction_consistency: float = 0.65
    swipe_vertical_dominance: float = 0.70
    swipe_block_min_folded_fingers: int = 3
    swipe_cooldown_seconds: float = 0.5

    like_hold_seconds: float = 0.3
    like_hold_radius: float = 0.03
    like_closed_finger_ratio: float = 0.82
    like_min_folded_fingers: int = 3
    like_thumb_extended_ratio: float = 0.55
    like_thumb_tip_above_palm_ratio: float = 0.12
    like_thumb_highest_margin_ratio: float = 0.02
    like_recent_motion_limit: float = 0.09
    like_cooldown_seconds: float = 0.5

    active_window_keyword: str = "tiktok"
    active_window_name: str = "TikTok"
    overlay_action_display_seconds: float = 1.8
    overlay_font_scale: float = 0.5
    overlay_line_height: int = 22

    key_mapping: dict[str, str] = field(
        default_factory=lambda: {
            "swipe_up": "pagedown",
            "swipe_down": "pageup",
            "like": "l",
        }
    )
