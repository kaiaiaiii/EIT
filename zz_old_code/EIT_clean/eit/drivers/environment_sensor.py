"""Serial temperature/humidity sensor for EIT (pyserial >= 3.5).

Copy to eit/drivers/environment_sensor.py.
Expected ASCII lines: b'38.61%\t20.98C\n' (CRLF also accepted).
Keep one instance open for the measurement series. No background thread.
"""

from datetime import datetime
import math
import re
import time

import serial


_NUMBER = rb"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+))"
_LINE = re.compile(_NUMBER + rb"%[ \t]+" + _NUMBER + rb"C")


def _timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class EnvironmentSensor:
    """Read a fresh complete line; tolerate boot messages and broken bytes.

    Settings: 8 data bits, no parity, 1 stop bit, no flow control.
    An unavailable/configured port raises at initialization. Later read errors
    can be logged without aborting EIT by using read_or_error().
    """

    def __init__(self, port, baudrate=115200, timeout_s=5.0):
        if not isinstance(port, str) or not port.strip():
            raise ValueError("environment.port muss einen seriellen Port enthalten")
        self.timeout_s = float(timeout_s)
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("environment.timeout_s muss endlich und positiv sein")
        self._serial = serial.Serial(
            port=port, baudrate=baudrate, timeout=0.2,
            bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            xonxoff=False, rtscts=False, dsrdtr=False,
        )

    def close(self):
        self._serial.close()

    def read(self):
        """Return one fresh reading or raise TimeoutError/serial.SerialException.

        Clear queued historical readings; discard through the first newline
        to avoid interpreting a truncated leading number as a valid reading.
        timestamp is the host receive time, not a sensor-supplied timestamp.
        """
        deadline = time.monotonic() + self.timeout_s
        self._serial.reset_input_buffer()
        line = bytearray()
        discard = True
        invalid_lines = 0

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Kein gültiger Umweltmesswert innerhalb {self.timeout_s:g} s "
                    f"({invalid_lines} ungültige Zeilen)"
                )
            self._serial.timeout = min(0.2, remaining)
            chunk = self._serial.read(min(max(self._serial.in_waiting, 1), 1024))
            for byte in chunk:
                if byte == 10:  # LF; optional CR removed below
                    if discard:
                        discard = False
                        line.clear()
                        continue
                    match = _LINE.fullmatch(bytes(line).strip(b" \t\r"))
                    line.clear()
                    if match is not None:
                        humidity, temperature = map(float, match.groups())
                        if (math.isfinite(temperature)
                                and math.isfinite(humidity)
                                and 0 <= humidity <= 100):
                            return {
                                "status": "ok",
                                "timestamp": _timestamp(),
                                "temperature_c": temperature,
                                "relative_humidity_percent": humidity,
                            }
                    invalid_lines += 1
                elif not discard:
                    line.append(byte)
                    if len(line) > 128:
                        # Bound memory even for endless boot noise without LF.
                        line.clear()
                        discard = True
                        invalid_lines += 1

    def read_or_error(self):
        """Return JSON-safe error metadata instead of aborting a measurement."""
        try:
            return self.read()
        except (TimeoutError, OSError) as exc:
            return {
                "status": "error",
                "timestamp": _timestamp(),
                "temperature_c": None,
                "relative_humidity_percent": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
