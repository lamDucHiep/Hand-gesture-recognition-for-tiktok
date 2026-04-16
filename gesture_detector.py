from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from config import AppConfig
from hand_tracker import HandObservation
from utils import PointEMA, TimedPoint, distance_2d, format_seconds, path_length, trim_history


@dataclass
class DetectionResult:
    state: str
    gesture: str | None
    cooldown_remaining: float
    debug_message: str
    last_action_text: str


class GestureDetector:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._history: deque[TimedPoint] = deque()
        self._ema = PointEMA(alpha=config.ema_alpha)
        self._cooldown_until = 0.0
        self._lost_hand_frames = 0
        self._like_hold_start: float | None = None
        self._like_anchor: tuple[float, float] | None = None
        self._last_action_text = "WAITING FOR GESTURE"

    def update(self, observation: HandObservation) -> DetectionResult:
        now = observation.timestamp
        cooldown_remaining = max(0.0, self._cooldown_until - now)

        if not observation.hand_present or observation.palm_center_norm is None:
            return self._handle_missing_hand(cooldown_remaining)

        self._lost_hand_frames = 0
        smoothed_center = self._ema.update(observation.palm_center_norm)
        self._history.append((now, smoothed_center[0], smoothed_center[1]))
        trim_history(self._history, now, self.config.history_window_seconds)

        if cooldown_remaining > 0.0:
            self._history.clear()
            self._reset_like_hold()
            return DetectionResult(
                state="cooldown",
                gesture=None,
                cooldown_remaining=cooldown_remaining,
                debug_message=f"Cooldown active: {format_seconds(cooldown_remaining)}",
                last_action_text=self._last_action_text,
            )

        if self._is_thumbs_up(observation):
            like_ready, debug_message = self._update_like_candidate(now, smoothed_center)
            if like_ready:
                return self._trigger_action(
                    action="like",
                    now=now,
                    cooldown_seconds=self.config.like_cooldown_seconds,
                    action_text="LIKE DETECTED",
                )

            return DetectionResult(
                state="tracking",
                gesture=None,
                cooldown_remaining=0.0,
                debug_message=debug_message,
                last_action_text=self._last_action_text,
            )

        if self._is_closed_hand(observation):
            self._reset_like_hold()
            return DetectionResult(
                state="tracking",
                gesture=None,
                cooldown_remaining=0.0,
                debug_message="Closed hand detected. Open your palm to swipe.",
                last_action_text=self._last_action_text,
            )

        self._reset_like_hold()
        swipe_action = self._detect_swipe()
        if swipe_action == "swipe_up":
            return self._trigger_action(
                action="swipe_up",
                now=now,
                cooldown_seconds=self.config.swipe_cooldown_seconds,
                action_text="SWIPE UP DETECTED",
            )

        if swipe_action == "swipe_down":
            return self._trigger_action(
                action="swipe_down",
                now=now,
                cooldown_seconds=self.config.swipe_cooldown_seconds,
                action_text="SWIPE DOWN DETECTED",
            )

        return DetectionResult(
            state="tracking",
            gesture=None,
            cooldown_remaining=0.0,
            debug_message="Move one open hand up or down. Hold a thumbs up to like.",
            last_action_text=self._last_action_text,
        )

    def _handle_missing_hand(self, cooldown_remaining: float) -> DetectionResult:
        self._lost_hand_frames += 1
        if self._lost_hand_frames >= self.config.lost_hand_reset_frames:
            self._history.clear()
            self._ema.reset()
            self._reset_like_hold()

        state = "cooldown" if cooldown_remaining > 0.0 else "idle"
        debug_message = (
            f"No hand detected. Cooldown: {format_seconds(cooldown_remaining)}"
            if cooldown_remaining > 0.0
            else "No hand detected. Show one hand to the camera."
        )
        return DetectionResult(
            state=state,
            gesture=None,
            cooldown_remaining=cooldown_remaining,
            debug_message=debug_message,
            last_action_text=self._last_action_text,
        )

    def _detect_swipe(self) -> str | None:
        if len(self._history) < self.config.min_history_samples:
            return None

        points = list(self._history)
        duration = points[-1][0] - points[0][0]
        if duration < self.config.swipe_min_duration or duration > self.config.swipe_max_duration:
            return None

        first_point = points[0]
        last_point = points[-1]
        net_dx = last_point[1] - first_point[1]
        net_dy = last_point[2] - first_point[2]

        if abs(net_dx) > self.config.swipe_max_distance_x:
            return None

        if net_dy <= -self.config.swipe_min_distance_y:
            target_sign = -1
            candidate = "swipe_up"
        elif net_dy >= self.config.swipe_min_distance_y:
            target_sign = 1
            candidate = "swipe_down"
        else:
            return None

        deltas_y = [current[2] - previous[2] for previous, current in zip(points, points[1:])]
        meaningful_deltas = [delta for delta in deltas_y if abs(delta) >= 0.001]
        if not meaningful_deltas:
            return None

        matching_count = sum(
            1 for delta in meaningful_deltas if (delta > 0 and target_sign > 0) or (delta < 0 and target_sign < 0)
        )
        direction_consistency = matching_count / len(meaningful_deltas)
        if direction_consistency < self.config.swipe_direction_consistency:
            return None

        total_path = path_length(points)
        if total_path <= 0.0:
            return None

        vertical_path = sum(abs(delta) for delta in deltas_y)
        vertical_dominance = vertical_path / total_path
        if vertical_dominance < self.config.swipe_vertical_dominance:
            return None

        return candidate

    def _update_like_candidate(
        self, now: float, palm_center_norm: tuple[float, float]
    ) -> tuple[bool, str]:
        if not self._recent_motion_is_small():
            self._like_hold_start = None
            self._like_anchor = None
            return False, "Thumbs up detected. Hold it still to like."

        if self._like_anchor is None or self._like_hold_start is None:
            self._like_anchor = palm_center_norm
            self._like_hold_start = now
            return False, f"Thumbs up detected. Hold for {format_seconds(self.config.like_hold_seconds)}."

        if distance_2d(self._like_anchor, palm_center_norm) > self.config.like_hold_radius:
            self._like_anchor = palm_center_norm
            self._like_hold_start = now
            return False, "Thumb moved too much. Hold it still to like."

        elapsed = now - self._like_hold_start
        remaining = max(0.0, self.config.like_hold_seconds - elapsed)
        if remaining <= 0.0:
            return True, "Thumbs up hold confirmed."

        return False, f"Hold thumbs up for {format_seconds(remaining)}."

    def _recent_motion_is_small(self) -> bool:
        if len(self._history) < 2:
            return True

        points = list(self._history)
        first_point = points[0]
        last_point = points[-1]
        net_displacement = distance_2d((first_point[1], first_point[2]), (last_point[1], last_point[2]))
        if net_displacement > self.config.like_recent_motion_limit:
            return False

        if path_length(points) > self.config.like_recent_motion_limit * 1.5:
            return False

        vertical_displacement = abs(last_point[2] - first_point[2])
        return vertical_displacement < self.config.like_recent_motion_limit

    def _is_thumbs_up(self, observation: HandObservation) -> bool:
        landmarks = observation.landmarks_norm
        if len(landmarks) < 21:
            return False

        hand_scale = self._get_hand_scale(landmarks)
        if hand_scale <= 0.0:
            return False

        folded_fingers = self._count_folded_fingers(landmarks, hand_scale)
        if folded_fingers < self.config.like_min_folded_fingers:
            return False

        palm_center_y = (
            observation.palm_center_norm[1]
            if observation.palm_center_norm is not None
            else (landmarks[0][1] + landmarks[5][1] + landmarks[9][1] + landmarks[13][1] + landmarks[17][1]) / 5.0
        )
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        other_tip_ys = [landmarks[index][1] for index in (8, 12, 16, 20)]

        thumb_length = distance_2d(
            (thumb_tip[0], thumb_tip[1]),
            (thumb_mcp[0], thumb_mcp[1]),
        )
        if thumb_length < self.config.like_thumb_extended_ratio * hand_scale:
            return False

        if thumb_tip[1] > palm_center_y - self.config.like_thumb_tip_above_palm_ratio * hand_scale:
            return False

        highest_other_tip_y = min(other_tip_ys)
        if thumb_tip[1] > highest_other_tip_y - self.config.like_thumb_highest_margin_ratio * hand_scale:
            return False

        return thumb_tip[1] < thumb_ip[1] and thumb_tip[1] < thumb_mcp[1]

    def _is_closed_hand(self, observation: HandObservation) -> bool:
        landmarks = observation.landmarks_norm
        if len(landmarks) < 21:
            return False

        hand_scale = self._get_hand_scale(landmarks)
        if hand_scale <= 0.0:
            return False

        folded_fingers = self._count_folded_fingers(landmarks, hand_scale)
        return folded_fingers >= self.config.swipe_block_min_folded_fingers

    def _count_folded_fingers(
        self, landmarks: list[tuple[float, float, float]], hand_scale: float
    ) -> int:
        finger_pairs = ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17))
        folded_fingers = 0
        for tip_index, pip_index, mcp_index in finger_pairs:
            tip = (landmarks[tip_index][0], landmarks[tip_index][1])
            mcp = (landmarks[mcp_index][0], landmarks[mcp_index][1])
            finger_curled = (
                distance_2d(tip, mcp) < self.config.like_closed_finger_ratio * hand_scale
                or landmarks[tip_index][1] > landmarks[pip_index][1]
                or landmarks[tip_index][1] > landmarks[mcp_index][1]
            )
            if finger_curled:
                folded_fingers += 1
        return folded_fingers

    @staticmethod
    def _get_hand_scale(landmarks: list[tuple[float, float, float]]) -> float:
        index_mcp = (landmarks[5][0], landmarks[5][1])
        pinky_mcp = (landmarks[17][0], landmarks[17][1])
        return distance_2d(index_mcp, pinky_mcp)

    def _trigger_action(
        self, action: str, now: float, cooldown_seconds: float, action_text: str
    ) -> DetectionResult:
        self._cooldown_until = now + cooldown_seconds
        self._history.clear()
        self._ema.reset()
        self._reset_like_hold()
        self._last_action_text = action_text
        return DetectionResult(
            state="cooldown",
            gesture=action,
            cooldown_remaining=cooldown_seconds,
            debug_message=action_text,
            last_action_text=self._last_action_text,
        )

    def _reset_like_hold(self) -> None:
        self._like_hold_start = None
        self._like_anchor = None
