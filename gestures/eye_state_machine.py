from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class EyeState(str, Enum):
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    OPENING = "opening"


@dataclass(slots=True)
class BlinkResult:
    is_closed: bool
    blink_detected: bool = False
    closed_since: float | None = None
    duration_ms: float = 0.0


class EyeStateMachine:
    def __init__(
        self,
        close_threshold: float,
        open_threshold: float,
        close_frames: int,
        open_frames: int,
        min_blink_ms: float,
        max_blink_ms: float,
        debounce_ms: float,
    ):
        self.close_threshold = close_threshold
        self.open_threshold = open_threshold
        self.close_frames = max(1, close_frames)
        self.open_frames = max(1, open_frames)
        self.min_blink_ms = min_blink_ms
        self.max_blink_ms = max_blink_ms
        self.debounce_seconds = debounce_ms / 1000.0
        self.state = EyeState.OPEN
        self.closed_since: float | None = None
        self.candidate_since: float | None = None
        self.close_count = 0
        self.open_count = 0
        self.last_blink_time = -999.0

    def update(self, ear: float, now: float) -> BlinkResult:
        if self.state == EyeState.OPEN:
            self._handle_open(ear, now)
        elif self.state == EyeState.CLOSING:
            self._handle_closing(ear, now)
        elif self.state == EyeState.CLOSED:
            blink = self._handle_closed(ear, now)
            if blink is not None:
                return blink
        elif self.state == EyeState.OPENING:
            blink = self._handle_opening(ear, now)
            if blink is not None:
                return blink
        return BlinkResult(is_closed=self.state in (EyeState.CLOSED, EyeState.OPENING), closed_since=self.closed_since)

    def reset(self) -> None:
        self.state = EyeState.OPEN
        self.closed_since = None
        self.candidate_since = None
        self.close_count = 0
        self.open_count = 0

    def _handle_open(self, ear: float, now: float) -> None:
        if ear < self.close_threshold:
            self.state = EyeState.CLOSING
            self.candidate_since = now
            self.close_count = 1
            if self.close_count >= self.close_frames:
                self.state = EyeState.CLOSED
                self.closed_since = now
                self.open_count = 0

    def _handle_closing(self, ear: float, now: float) -> None:
        if ear < self.close_threshold:
            self.close_count += 1
            if self.close_count >= self.close_frames:
                self.state = EyeState.CLOSED
                self.closed_since = self.candidate_since or now
                self.open_count = 0
        elif ear > self.open_threshold:
            self.state = EyeState.OPEN
            self.candidate_since = None
            self.close_count = 0

    def _handle_closed(self, ear: float, now: float) -> BlinkResult | None:
        if ear > self.open_threshold:
            self.state = EyeState.OPENING
            self.open_count = 1
            if self.open_count >= self.open_frames:
                duration_ms = (now - (self.closed_since or now)) * 1000.0
                valid = self.min_blink_ms <= duration_ms <= self.max_blink_ms
                debounced = now - self.last_blink_time >= self.debounce_seconds
                self.state = EyeState.OPEN
                self.closed_since = None
                self.candidate_since = None
                self.close_count = 0
                self.open_count = 0
                if valid and debounced:
                    self.last_blink_time = now
                    return BlinkResult(is_closed=False, blink_detected=True, duration_ms=duration_ms)
                return BlinkResult(is_closed=False, duration_ms=duration_ms)
        return None

    def _handle_opening(self, ear: float, now: float) -> BlinkResult | None:
        if ear > self.open_threshold:
            self.open_count += 1
            if self.open_count >= self.open_frames:
                duration_ms = (now - (self.closed_since or now)) * 1000.0
                valid = self.min_blink_ms <= duration_ms <= self.max_blink_ms
                debounced = now - self.last_blink_time >= self.debounce_seconds
                self.state = EyeState.OPEN
                self.closed_since = None
                self.candidate_since = None
                self.close_count = 0
                self.open_count = 0
                if valid and debounced:
                    self.last_blink_time = now
                    return BlinkResult(is_closed=False, blink_detected=True, duration_ms=duration_ms)
                return BlinkResult(is_closed=False, duration_ms=duration_ms)
        elif ear < self.close_threshold:
            self.state = EyeState.CLOSED
            self.open_count = 0
        return None
