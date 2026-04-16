from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Iterable
from urllib.request import urlopen
import shutil


Point2D = tuple[float, float]
TimedPoint = tuple[float, float, float]


def distance_2d(first: Point2D, second: Point2D) -> float:
    dx = first[0] - second[0]
    dy = first[1] - second[1]
    return (dx * dx + dy * dy) ** 0.5


def mean_point(points: Iterable[Point2D]) -> Point2D:
    point_list = list(points)
    if not point_list:
        return 0.0, 0.0

    sum_x = sum(point[0] for point in point_list)
    sum_y = sum(point[1] for point in point_list)
    return sum_x / len(point_list), sum_y / len(point_list)


def trim_history(history: Deque[TimedPoint], now: float, max_age: float) -> None:
    while history and now - history[0][0] > max_age:
        history.popleft()


def path_length(points: list[TimedPoint]) -> float:
    if len(points) < 2:
        return 0.0

    total = 0.0
    for previous, current in zip(points, points[1:]):
        total += distance_2d((previous[1], previous[2]), (current[1], current[2]))
    return total


def format_seconds(seconds: float) -> str:
    return f"{max(0.0, seconds):.1f}s"


def ensure_downloaded_file(url: str, destination: Path) -> Path:
    if destination.exists():
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=30) as response, destination.open("wb") as file_handle:
        shutil.copyfileobj(response, file_handle)
    return destination


@dataclass
class PointEMA:
    alpha: float
    value: Point2D | None = None

    def reset(self) -> None:
        self.value = None

    def update(self, point: Point2D) -> Point2D:
        if self.value is None:
            self.value = point
            return point

        next_x = self.alpha * point[0] + (1.0 - self.alpha) * self.value[0]
        next_y = self.alpha * point[1] + (1.0 - self.alpha) * self.value[1]
        self.value = (next_x, next_y)
        return self.value
