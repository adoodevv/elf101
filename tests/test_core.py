import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from elf_core.ledger import Ledger
from elf_core.planner import TrayItem, next_pick, status_message
from elf_core.guard import MotionGate

R = {"milo": 2, "tea": 1}

def item(l, c=0.9, x=0.2): return TrayItem(l, c, (x, 0.0, 0.0))

def test_fills_first_hamper_first():
    led = Ledger(R, 2)
    p = next_pick(led, [item("tea"), item("milo")])
    assert p.hamper == 0
    led.record(0, "milo"); led.record(0, "milo"); led.record(0, "tea")
    assert led.is_complete(0)
    assert next_pick(led, [item("tea")]).hamper == 1

def test_ignores_unneeded_and_low_conf():
    led = Ledger(R, 1)
    led.record(0, "tea")
    assert next_pick(led, [item("tea"), item("milo", c=0.3)]) is None

def test_record_rejects_overfill():
    led = Ledger(R, 1); led.record(0, "tea")
    try: led.record(0, "tea"); assert False
    except ValueError: pass

def test_hampers_possible():
    led = Ledger(R, 3); led.record(0, "milo"); led.record(0, "milo")
    assert led.hampers_possible({"tea": 1}) == 1
    assert led.hampers_possible({"tea": 3, "milo": 4}) == 3
    assert "Hamper 1 needs 1 tea" in status_message(led, [item("tea")])

def test_persistence(tmp_path):
    cfg = tmp_path / "c.json"; cfg.write_text(json.dumps({"hampers": 2, "recipe": R}))
    st = str(tmp_path / "s.json")
    a = Ledger.from_config(str(cfg), st); a.record(1, "milo")
    b = Ledger.from_config(str(cfg), st)
    assert b.counts[1]["milo"] == 1

def test_gate_fails_safe():
    g = MotionGate()
    assert not g.may_move(0.0)                 # no message yet
    g.update(True, 0.0); assert not g.may_move(0.1)   # resume delay
    g.update(True, 1.0); assert g.may_move(1.1)
    assert not g.may_move(1.5)                 # stale message
    g.update(False, 2.0); assert not g.may_move(2.0)
    g.update(True, 2.1); g.update(True, 3.2); assert g.may_move(3.2)
    g.press_estop(); assert not g.may_move(3.2)
    g.reset(); assert g.may_move(3.25)
