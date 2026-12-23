"""Motion gate for the hand pause. Fails safe: no fresh 'clear' message means stop."""
from __future__ import annotations


class MotionGate:
    """Every detector in `sources` must keep reporting "clear"; one that sees a hand, or goes
    quiet, holds the arm."""

    def __init__(self, max_age: float = 0.2, resume_delay: float = 1.0, sources=("hands",)):
        self.max_age = max_age          # a 'clear' older than this counts as 'hand present'
        self.resume_delay = resume_delay  # workspace must stay clear this long before moving
        self._msg_t = {s: None for s in sources}
        self._clear = {s: False for s in sources}
        self._clear_since = {s: None for s in sources}
        self.estop = False              # latched; only reset() clears it

    def update(self, clear: bool, t: float, source: str | None = None) -> None:
        s = source or next(iter(self._msg_t))
        self._msg_t[s] = t
        if clear and not self._clear[s]:
            self._clear_since[s] = t
        if not clear:
            self._clear_since[s] = None
        self._clear[s] = clear

    def press_estop(self) -> None:
        self.estop = True

    def reset(self) -> None:
        self.estop = False

    def why_blocked(self, now: float) -> str:
        if self.estop:
            return "Waiting: the stop button is latched."
        quiet = [s for s, t in self._msg_t.items() if t is None or now - t > self.max_age]
        if quiet:
            return f"Waiting: no messages from the {' and '.join(quiet)} detector. Is it running?"
        if not all(self._clear.values()):
            return "Waiting: a hand is in view."
        return "Waiting for the workspace to stay clear."

    def may_move(self, now: float) -> bool:
        if self.estop:
            return False
        for s, t in self._msg_t.items():
            if t is None or not self._clear[s] or now - t > self.max_age:
                return False
            if now - self._clear_since[s] < self.resume_delay:
                return False
        return True
