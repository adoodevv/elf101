"""The stop button on the RDK X5 40-pin header, read with Hobot.GPIO.

Wiring (BOARD numbering, default pin 37):
  - momentary button between pin 37 and GND (pin 39),
  - 10 kOhm resistor from pin 37 to 3.3 V (pin 1).
Hobot.GPIO accepts pull_up_down but doesn't apply it on every image, so use the
external resistor. Pressed reads 0 -> "pressed_level": 0.

Better: a normally-closed mushroom button between pin 37 and GND. Then the pin
reads 0 normally and 1 when pressed *or when a wire comes loose*, so a broken
wire also stops the arm. Set "pressed_level": 1 for that wiring.

This is a software stop: the arm stops at its next control tick (20 ms) and holds
position. To cut power to the servos with no software involved, put a latching
switch in the servo supply line as well.
"""
from __future__ import annotations

import threading
import time


class EStopButton:
    def __init__(self, pin: int = 37, pressed_level: int = 0, poll_hz: float = 100.0,
                 on_press=None):
        import Hobot.GPIO as GPIO  # preinstalled on the RDK image

        self.GPIO = GPIO
        self.pin = pin
        self.pressed_level = pressed_level
        self.period = 1.0 / poll_hz
        self.on_press = on_press
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(pin, GPIO.IN)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def pressed(self) -> bool:
        return self.GPIO.input(self.pin) == self.pressed_level

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        was = False
        while not self._stop.is_set():
            now = self.pressed()
            if now and not was and self.on_press:
                self.on_press(time.monotonic())
            was = now
            time.sleep(self.period)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1)
        self.GPIO.cleanup(self.pin)
