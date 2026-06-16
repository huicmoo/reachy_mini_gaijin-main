"""ESP32-S3 eye controller via serial communication.

Manages the serial connection to an ESP32-S3 dual-screen LCD eye module.
Supports 7 eye states (AWAIT, NORMAL, AWAKEN, LISTENING, THINKING, RESPONSE, ERROR)
with automatic port detection, deduplication, and auto-reconnect on failure.

Protocol:
    Baud rate: 115200
    Format: ASCII command + newline (e.g. ``NORMAL\\n``)
    States: AWAIT, NORMAL, AWAKEN, LISTENING, THINKING, RESPONSE, ERROR

Example::

    from reachy_mini.io.eye_controller import EyeController

    ctrl = EyeController()
    ctrl.connect()
    ctrl.send_state("LISTENING")   # eyes show listening animation
    ctrl.send_state("THINKING")    # eyes show thinking animation
    ctrl.send_state("NORMAL")      # eyes return to default
    ctrl.disconnect()
"""

from __future__ import annotations

import logging
import platform
import threading
import time
from typing import Optional

_logger = logging.getLogger(__name__)

# Valid eye states recognized by the ESP32 firmware.
VALID_STATES = (
    "AWAIT",
    "NORMAL",
    "AWAKEN",
    "LISTENING",
    "THINKING",
    "RESPONSE",
    "ERROR",
)

# Serial ports to probe, in order of priority.
# Linux: /dev/ttyACM* (USB CDC) preferred over /dev/ttyUSB* (CH340/CP2102)
# Windows: COM3-COM5 typical for USB-serial devices
_PORT_CANDIDATES_LINUX = ["/dev/ttyACM0", "/dev/ttyACM1", "/dev/ttyUSB0", "/dev/ttyUSB1"]
_PORT_CANDIDATES_WINDOWS = ["COM3", "COM4", "COM5", "COM6"]
_PORT_CANDIDATES_DARWIN = ["/dev/cu.usbmodem*", "/dev/cu.usbserial-*"]

# Cooldown between reconnection attempts (seconds).
_RECONNECT_COOLDOWN = 2.0


class EyeController:
    """Thread-safe serial manager for the ESP32-S3 eye module.

    Automatically detects the serial port on first :meth:`connect` call.
    Deduplicates consecutive identical state commands to reduce serial traffic.
    On serial errors, automatically attempts reconnection after a cooldown.

    Attributes:
        port: The serial port path currently in use (e.g. ``/dev/ttyACM0``),
            or ``None`` if not connected.
    """

    def __init__(self, baudrate: int = 115200, timeout: float = 1.0) -> None:
        self._baudrate = baudrate
        self._timeout = timeout
        self._serial = None
        self._lock = threading.Lock()
        self._last_state: Optional[str] = None
        self._last_connect_attempt: float = 0.0
        self.port: Optional[str] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """Attempt to open a serial connection to the ESP32.

        Probes candidate ports in order and returns ``True`` on the first
        successful connection.  Sets :attr:`port` on success.

        Returns:
            bool: ``True`` if connected, ``False`` otherwise.
        """
        with self._lock:
            return self._connect_unlocked()

    def send_state(self, state: str) -> bool:
        """Send an eye state command to the ESP32.

        If *state* is the same as the last successfully sent state, the
        command is skipped (deduplication).  If the serial connection is
        not open, an automatic reconnection is attempted.

        Args:
            state: One of :data:`VALID_STATES` (case-insensitive).

        Returns:
            bool: ``True`` if the command was sent (or deduplicated),
                ``False`` on error.
        """
        state_upper = state.upper()
        if state_upper not in VALID_STATES:
            _logger.warning("Invalid eye state: %r (valid: %s)", state, VALID_STATES)
            return False

        with self._lock:
            # Dedup: skip if same as last sent state.
            if state_upper == self._last_state:
                return True

            if self._serial is None or not self._serial.is_open:
                if not self._connect_unlocked():
                    return False

            try:
                self._serial.write(f"{state_upper}\n".encode("ascii"))
                self._serial.flush()
                self._last_state = state_upper
                _logger.debug("Eye state sent: %s", state_upper)
                return True
            except Exception:
                _logger.exception("Error sending eye state %s, disconnecting", state_upper)
                self._disconnect_unlocked()
                return False

    def get_status(self) -> dict:
        """Return a status dict with current connection info.

        Returns:
            dict with keys ``connected``, ``port``, ``last_state``.
        """
        with self._lock:
            return {
                "connected": self._serial is not None and self._serial.is_open,
                "port": self.port,
                "last_state": self._last_state,
            }

    def disconnect(self) -> None:
        """Close the serial connection (if open)."""
        with self._lock:
            self._disconnect_unlocked()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _connect_unlocked(self) -> bool:
        """Internal connect — caller must hold ``self._lock``."""
        # Cooldown guard: don't attempt reconnection more often than
        # _RECONNECT_COOLDOWN seconds apart.
        now = time.monotonic()
        if now - self._last_connect_attempt < _RECONNECT_COOLDOWN:
            return self._serial is not None and self._serial.is_open
        self._last_connect_attempt = now

        candidates = self._get_port_candidates()
        for port in candidates:
            try:
                import serial

                s = serial.Serial(port, self._baudrate, timeout=self._timeout)
                # Brief test: send a state to verify communication.
                s.write(b"NORMAL\n")
                s.flush()
                self._serial = s
                self.port = port
                self._last_state = "NORMAL"
                _logger.info("EyeController connected to %s", port)
                return True
            except Exception:
                _logger.debug("Eye port %s not available", port)
                continue

        _logger.warning("No ESP32 eye module found on any candidate port")
        return False

    def _disconnect_unlocked(self) -> None:
        """Internal disconnect — caller must hold ``self._lock``."""
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
            self._last_state = None
            _logger.info("EyeController disconnected")

    @staticmethod
    def _get_port_candidates() -> list[str]:
        """Return a list of serial port paths to probe."""
        system = platform.system()
        if system == "Linux":
            return _PORT_CANDIDATES_LINUX
        elif system == "Windows":
            return _PORT_CANDIDATES_WINDOWS
        elif system == "Darwin":
            return _PORT_CANDIDATES_DARWIN
        return []
