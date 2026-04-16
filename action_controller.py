from __future__ import annotations

from dataclasses import dataclass

import pyautogui
import pygetwindow as gw

from config import AppConfig


@dataclass
class ActionResult:
    success: bool
    message: str
    os_command_name: str


class TikTokActionController:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        pyautogui.PAUSE = 0.0

    def execute(self, action: str) -> ActionResult:
        key_name = self.config.key_mapping.get(action)
        if not key_name:
            return ActionResult(
                success=False,
                message=f"NO OS MAPPING FOR ACTION: {action.upper()}",
                os_command_name="",
            )

        active_title = self._get_active_window_title()
        if self.config.active_window_keyword not in active_title.lower():
            return ActionResult(
                success=False,
                message=f"ACTIVE WINDOW IS NOT {self.config.active_window_name.upper()}",
                os_command_name=key_name,
            )

        try:
            pyautogui.press(key_name)
        except Exception as exc:  # pragma: no cover - OS specific path.
            return ActionResult(
                success=False,
                message=f"FAILED TO SEND {key_name.upper()}: {exc}",
                os_command_name=key_name,
            )

        return ActionResult(
            success=True,
            message=f"SENT {key_name.upper()} TO {self.config.active_window_name.upper()}",
            os_command_name=key_name,
        )

    @staticmethod
    def _get_active_window_title() -> str:
        try:
            active_window = gw.getActiveWindow()
        except Exception:
            return ""

        if active_window is None:
            return ""

        title = active_window.title or ""
        return title.strip()
