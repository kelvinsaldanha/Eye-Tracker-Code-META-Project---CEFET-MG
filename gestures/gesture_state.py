from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .gesture_cooldowns import GestureCooldowns
from .gesture_timers import GestureTimers


class GestureFlow(str, Enum):
    WAITING = "aguardando"
    DETECTING = "piscando"
    CONFIRMED = "confirmado"
    COOLDOWN = "cooldown"


@dataclass(slots=True)
class GestureState:
    dragging: bool = False
    scrolling: bool = False
    cursor_frozen: bool = False
    tracking_paused: bool = False
    menu_open: bool = False
    left_hold_start: float | None = None
    right_hold_start: float | None = None
    both_closed_start: float | None = None
    last_right_blink_time: float | None = None
    last_event_time: dict[str, float] | None = None
    cooldowns: GestureCooldowns | None = None
    timers: GestureTimers | None = None
    brow_was_raised: bool = False
    smile_was_active: bool = False
    freeze_combo_was_active: bool = False
    suppress_blink_events: bool = False
    pending_drag_toggle: bool = False
    eyebrow_hold_start: float | None = None
    eyebrow_release_start: float | None = None
    flow: GestureFlow = GestureFlow.WAITING
    pending_event: object | None = None
    pending_event_since: float | None = None
    last_confirmed_event: object | None = None
    last_confirmed_time: float = -999.0
    calibrating: bool = False

    def __post_init__(self) -> None:
        if self.last_event_time is None:
            self.last_event_time = {}
        if self.cooldowns is None:
            self.cooldowns = GestureCooldowns()
        if self.timers is None:
            self.timers = GestureTimers()

    def allowed(self, name: str, now: float, cooldown: float) -> bool:
        return self.cooldowns.allowed(name, now, cooldown)

    def clear_pending_event(self) -> None:
        self.pending_event = None
        self.pending_event_since = None
