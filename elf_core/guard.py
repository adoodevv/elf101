"""Motion gate for the hand pause. Fails safe: no fresh 'clear' message means stop."""
from __future__ import annotations


class MotionGate:
    def __init__(self, max_age: float = 0.2, resume_delay: float = 1.0):
        self.max_age = max_age          # a 'clear' older than this counts as 'hand present'
        self.resume_delay = resume_delay  # workspace must stay clear this long before moving
        self._last_msg_t: float | None = None
        self._clear = False
        self._clear_since: float | None = None
        self.estop = False              # latched; only reset() clears it

    def update(self, clear: bool, t: float) -> None:
        self._last_msg_t = t
        if clear and not self._clear:
            self._clear_since = t
        if not clear:
            self._clear_since = None
        self._clear = clear

    def press_estop(self) -> None:
        self.estop = True

    def reset(self) -> None:
        self.estop = False

    def why_blocked(self, now: float) -> str:
        if self.estop:
            return "Waiting: the stop button is latched."
        if self._last_msg_t is None or now - self._last_msg_t > self.max_age:
            return "Waiting: no messages from the hand detector. Is it running?"
        if not self._clear:
            return "Waiting: a hand is in view."
        return "Waiting for the workspace to stay clear."

    def may_move(self, now: float) -> bool:
        if self.estop or self._last_msg_t is None or not self._clear:
            return False
        if now - self._last_msg_t > self.max_age:
            return False
        return self._clear_since is not None and now - self._clear_since >= self.resume_delay
