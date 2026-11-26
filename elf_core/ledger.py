"""Hamper ledger: what each hamper holds, what it still needs, and how many
more full hampers the remaining items could make. Saved after every change so
a crash or power cut loses nothing."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field


@dataclass
class Ledger:
    recipe: dict[str, int]
    hampers: int
    counts: list[dict[str, int]] = field(default_factory=list)
    path: str | None = None

    def __post_init__(self):
        if not self.counts:
            self.counts = [{k: 0 for k in self.recipe} for _ in range(self.hampers)]

    @classmethod
    def from_config(cls, cfg_path: str, state_path: str | None = None) -> "Ledger":
        cfg = json.load(open(cfg_path))
        led = cls(recipe=cfg["recipe"], hampers=cfg["hampers"], path=state_path)
        if state_path and os.path.exists(state_path):
            saved = json.load(open(state_path))
            if saved.get("recipe") == led.recipe and saved.get("hampers") == led.hampers:
                led.counts = saved["counts"]
        return led

    # --- queries -------------------------------------------------------
    def missing(self, h: int) -> dict[str, int]:
        return {k: n - self.counts[h][k] for k, n in self.recipe.items() if self.counts[h][k] < n}

    def is_complete(self, h: int) -> bool:
        return not self.missing(h)

    def needs(self, h: int, item: str) -> bool:
        return item in self.recipe and self.counts[h][item] < self.recipe[item]

    def hampers_possible(self, tray: dict[str, int]) -> int:
        """Full hampers still achievable from current partial hampers plus the tray.
        Fills the most-complete unfinished hampers first."""
        stock = dict(tray)
        done = sum(self.is_complete(h) for h in range(self.hampers))
        order = sorted((h for h in range(self.hampers) if not self.is_complete(h)),
                       key=lambda h: sum(self.missing(h).values()))
        for h in order:
            miss = self.missing(h)
            if all(stock.get(k, 0) >= n for k, n in miss.items()):
                for k, n in miss.items():
                    stock[k] -= n
                done += 1
        return done

    def summary(self, tray: dict[str, int] | None = None) -> dict:
        out = {
            "hampers": [{"counts": c, "missing": self.missing(i), "complete": self.is_complete(i)}
                        for i, c in enumerate(self.counts)],
            "complete": sum(self.is_complete(h) for h in range(self.hampers)),
        }
        if tray is not None:
            out["possible"] = self.hampers_possible(tray)
        return out

    # --- updates -------------------------------------------------------
    def record(self, h: int, item: str) -> None:
        if not self.needs(h, item):
            raise ValueError(f"hamper {h} does not need {item}")
        self.counts[h][item] += 1
        self.save()

    def save(self) -> None:
        if not self.path:
            return
        d = os.path.dirname(os.path.abspath(self.path))
        fd, tmp = tempfile.mkstemp(dir=d)
        with os.fdopen(fd, "w") as f:
            json.dump({"recipe": self.recipe, "hampers": self.hampers, "counts": self.counts}, f)
        os.replace(tmp, self.path)  # atomic: never a half-written ledger
