"""Robot state machine for coordinating eye, voice, and LLM states.

Provides a priority-based state machine that mediates between multiple event
sources (speech detection, LLM response, errors, idle timeout) and the
ESP32 eye controller.  Higher-priority states cannot be overridden by
lower-priority ones unless the high-priority lock expires.

State priority (higher number wins):

    ERROR(5) > AWAKEN(4) > RESPONSE(3) > THINKING(2) > LISTENING(1) > AWAIT/NORMAL(0)

Features:
    - **Priority gating**: A state transition is only accepted if the
      requested state's priority is >= the current state's priority.
    - **Debounce**: State transitions within 200 ms of the last transition
      are silently dropped (prevents rapid flickering).
    - **ERROR lockout**: Once ERROR is entered, no other state is accepted
      for 3 seconds.
    - **AWAKEN auto-downgrade**: AWAKEN automatically falls back to NORMAL
      after 2 seconds.
    - **Idle timeout**: If no events occur for 180 seconds, the state
      degrades to AWAIT (sleep / standby).

Example::

    from reachy_mini.io.eye_controller import EyeController
    from reachy_mini.utils.robot_state_machine import RobotStateMachine

    eyes = EyeController()
    eyes.connect()

    sm = RobotStateMachine(eye_controller=eyes)
    sm.request_state("LISTENING", source="speech")   # accepted -> LISTENING
    sm.request_state("THINKING", source="llm")        # accepted -> THINKING
    sm.request_state("NORMAL", source="idle")        # rejected (THINKING > NORMAL)
    sm.force_state("ERROR")                           # bypasses priority -> ERROR
    sm.tick()                                         # heartbeat (auto-downgrade / idle)
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

_logger = logging.getLogger(__name__)

# State -> priority mapping.
STATE_PRIORITY: dict[str, int] = {
    "AWAIT": 0,
    "NORMAL": 0,
    "AWAKEN": 4,
    "LISTENING": 1,
    "THINKING": 2,
    "RESPONSE": 3,
    "ERROR": 5,
}

# All valid states.
ALL_STATES = tuple(STATE_PRIORITY.keys())

# Timing constants (seconds).
DEBOUNCE_INTERVAL = 0.2
ERROR_LOCKOUT_DURATION = 3.0
AWAKEN_AUTO_DOWNGRADE = 2.0
IDLE_TIMEOUT = 180.0


class RobotStateMachine:
    """Thread-safe priority state machine for robot eye control.

    Args:
        eye_controller: An :class:`~reachy_mini.io.eye_controller.EyeController`
            instance (or any object with a ``send_state(str) -> bool`` method).
            Can be ``None`` for testing without hardware.

    Attributes:
        current_state: The current eye state string.
    """

    def __init__(self, eye_controller: Any = None) -> None:
        self._eye_controller = eye_controller
        self._lock = threading.Lock()
        self._current_state = "NORMAL"
        self._last_transition_time = 0.0
        self._error_lock_until = 0.0
        self._awaken_start_time = 0.0
        self._last_activity_time = time.monotonic()

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def current_state(self) -> str:
        """Current state string (thread-safe read)."""
        with self._lock:
            return self._current_state

    # ------------------------------------------------------------------
    # State transition API
    # ------------------------------------------------------------------

    def request_state(self, state: str, source: str = "") -> bool:
        """Request a state transition with priority gating.

        The transition is only accepted if the requested state's priority
        is >= the current state's priority, and the debounce / ERROR lockout
        intervals have elapsed.

        Args:
            state: Target state (one of :data:`ALL_STATES`).
            source: Human-readable source identifier for logging
                (e.g. ``"speech"``, ``"llm"``, ``"error"``).

        Returns:
            bool: ``True`` if the transition was accepted and the eye
                controller was notified.
        """
        state_upper = state.upper()
        if state_upper not in STATE_PRIORITY:
            _logger.warning("Unknown state %r from %s, ignored", state, source)
            return False

        now = time.monotonic()
        with self._lock:
            # Debounce: ignore rapid successive requests.
            if now - self._last_transition_time < DEBOUNCE_INTERVAL:
                return False

            # ERROR lockout: block all other states during lock period.
            if self._current_state == "ERROR" and state_upper != "ERROR":
                if now < self._error_lock_until:
                    _logger.debug(
                        "State %r from %s blocked: ERROR lock active (%.1fs remaining)",
                        state_upper,
                        source,
                        self._error_lock_until - now,
                    )
                    return False

            # Priority check: new state must be >= current priority.
            if STATE_PRIORITY[state_upper] < STATE_PRIORITY[self._current_state]:
                _logger.debug(
                    "State %r from %s blocked: priority %d < current %d (%s)",
                    state_upper,
                    source,
                    STATE_PRIORITY[state_upper],
                    STATE_PRIORITY[self._current_state],
                    self._current_state,
                )
                return False

            # Accept transition.
            return self._apply_state_unlocked(state_upper, now, source)

    def force_state(self, state: str, source: str = "tool") -> bool:
        """Force a state transition, bypassing priority checks.

        Used by LLM tool calls (e.g. ``eyes_control``) that should
        override whatever the automatic event system says.  Still
        respects ERROR lockout for safety.

        Args:
            state: Target state (one of :data:`ALL_STATES`).
            source: Human-readable source identifier for logging.

        Returns:
            bool: ``True`` if the transition was applied.
        """
        state_upper = state.upper()
        if state_upper not in STATE_PRIORITY:
            _logger.warning("Unknown state %r from %s, ignored", state, source)
            return False

        now = time.monotonic()
        with self._lock:
            # ERROR lockout still applies even for forced states.
            if self._current_state == "ERROR" and state_upper != "ERROR":
                if now < self._error_lock_until:
                    return False
            return self._apply_state_unlocked(state_upper, now, source)

    def tick(self) -> None:
        """Heartbeat called each event loop iteration.

        Handles timed transitions:

        - **AWAKEN auto-downgrade**: If AWAKEN has been active for
          :data:`AWAKEN_AUTO_DOWNGRADE` seconds, automatically falls
          back to NORMAL.
        - **Idle timeout**: If no activity has occurred for
          :data:`IDLE_TIMEOUT` seconds, transitions to AWAIT.
        """
        now = time.monotonic()
        with self._lock:
            # AWAKEN auto-downgrade.
            if self._current_state == "AWAKEN" and self._awaken_start_time > 0:
                if now - self._awaken_start_time >= AWAKEN_AUTO_DOWNGRADE:
                    self._apply_state_unlocked("NORMAL", now, "awaken_timeout")

            # Idle timeout.
            if now - self._last_activity_time >= IDLE_TIMEOUT:
                if self._current_state not in ("AWAIT", "ERROR"):
                    self._apply_state_unlocked("AWAIT", now, "idle_timeout")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_state_unlocked(self, state: str, now: float, source: str) -> bool:
        """Apply a state transition — caller must hold ``self._lock``.

        Sends the command to the eye controller and updates internal timers.
        """
        self._current_state = state
        self._last_transition_time = now
        self._last_activity_time = now

        # Set ERROR lockout timer.
        if state == "ERROR":
            self._error_lock_until = now + ERROR_LOCKOUT_DURATION
        # Track AWAKEN start time for auto-downgrade.
        if state == "AWAKEN":
            self._awaken_start_time = now
        else:
            self._awaken_start_time = 0.0

        # Notify eye controller (best-effort).
        if self._eye_controller is not None:
            try:
                self._eye_controller.send_state(state)
            except Exception:
                _logger.exception("Eye controller send failed for state %s", state)

        _logger.info("State -> %s (source: %s)", state, source)
        return True
