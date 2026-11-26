"""Chooses the next (item, hamper) pair from what the camera sees in the tray."""
from __future__ import annotations

from dataclasses import dataclass

from .ledger import Ledger


@dataclass
class TrayItem:
    label: str
    confidence: float
    xyz: tuple[float, float, float]  # metres, arm frame


@dataclass
class Pick:
    item: TrayItem
    hamper: int


def next_pick(ledger: Ledger, tray: list[TrayItem], min_conf: float = 0.6,
              skip: set[int] | None = None) -> Pick | None:
    """Fill hampers in order (finish hamper 0 before starting hamper 1), so a
    coordinator can take finished baskets away while the arm keeps working.
    Among usable items, prefer the most confident detection, then the nearest.
    `skip` holds indices of tray items that failed a grasp this round."""
    skip = skip or set()
    usable = [(i, t) for i, t in enumerate(tray) if t.confidence >= min_conf and i not in skip]
    for h in range(ledger.hampers):
        if ledger.is_complete(h):
            continue
        cands = [t for _, t in usable if ledger.needs(h, t.label)]
        if cands:
            best = max(cands, key=lambda t: (round(t.confidence, 1), -(t.xyz[0] ** 2 + t.xyz[1] ** 2)))
            return Pick(best, h)
    return None


def status_message(ledger: Ledger, tray: list[TrayItem], min_conf: float = 0.6) -> str:
    counts: dict[str, int] = {}
    for t in tray:
        if t.confidence >= min_conf:
            counts[t.label] = counts.get(t.label, 0) + 1
    if all(ledger.is_complete(h) for h in range(ledger.hampers)):
        return f"All {ledger.hampers} hampers are complete."
    h = next(h for h in range(ledger.hampers) if not ledger.is_complete(h))
    miss = ", ".join(f"{n} {k}" for k, n in ledger.missing(h).items())
    return (f"Hamper {h + 1} needs {miss}. "
            f"{ledger.hampers_possible(counts)} of {ledger.hampers} hampers possible with what's in the tray.")
