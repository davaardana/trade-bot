"""Clock abstraction (VirtualClock vs LiveClock) inspired by NautilusTrader."""

from __future__ import annotations

import heapq
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable


@dataclass(order=True, frozen=True, slots=True)
class TimeEvent:
    """Scheduled timer/alert event emitted by a Clock."""

    trigger_ns: int
    name: str = field(compare=False)
    callback: Callable[[TimeEvent], None] | None = field(default=None, compare=False)
    interval_ns: int = field(default=0, compare=False)


class Clock(ABC):
    """Unified time source for deterministic backtesting and live trading."""

    @abstractmethod
    def timestamp_ns(self) -> int:
        """Current UTC timestamp in nanoseconds."""

    def timestamp_s(self) -> float:
        return self.timestamp_ns() / 1_000_000_000

    def utc_now(self) -> datetime:
        return datetime.fromtimestamp(self.timestamp_s(), tz=timezone.utc)

    @abstractmethod
    def set_time_alert_ns(
        self,
        name: str,
        alert_time_ns: int,
        callback: Callable[[TimeEvent], None] | None = None,
    ) -> None:
        """Schedule a one-shot alert at ``alert_time_ns``."""

    @abstractmethod
    def set_timer_ns(
        self,
        name: str,
        interval_ns: int,
        callback: Callable[[TimeEvent], None] | None = None,
    ) -> None:
        """Schedule a recurring timer every ``interval_ns``."""

    @abstractmethod
    def cancel_timer(self, name: str) -> None:
        """Cancel a named timer or alert."""


class VirtualClock(Clock):
    """Deterministic manual clock for backtesting and simulation."""

    def __init__(self, initial_ns: int = 0) -> None:
        self._now_ns = initial_ns
        self._heap: list[TimeEvent] = []
        self._cancelled: set[str] = set()

    def timestamp_ns(self) -> int:
        return self._now_ns

    def set_time_alert_ns(
        self,
        name: str,
        alert_time_ns: int,
        callback: Callable[[TimeEvent], None] | None = None,
    ) -> None:
        self._cancelled.discard(name)
        heapq.heappush(self._heap, TimeEvent(alert_time_ns, name, callback, 0))

    def set_timer_ns(
        self,
        name: str,
        interval_ns: int,
        callback: Callable[[TimeEvent], None] | None = None,
    ) -> None:
        if interval_ns <= 0:
            raise ValueError("interval_ns must be positive")
        self._cancelled.discard(name)
        heapq.heappush(
            self._heap,
            TimeEvent(self._now_ns + interval_ns, name, callback, interval_ns),
        )

    def cancel_timer(self, name: str) -> None:
        self._cancelled.add(name)

    def advance_time(self, to_time_ns: int) -> list[TimeEvent]:
        """Advance clock to ``to_time_ns`` and return/fire all due events in order."""
        if to_time_ns < self._now_ns:
            raise ValueError(f"Cannot move clock backward: {to_time_ns} < {self._now_ns}")
        fired: list[TimeEvent] = []
        while self._heap and self._heap[0].trigger_ns <= to_time_ns:
            ev = heapq.heappop(self._heap)
            if ev.name in self._cancelled:
                continue
            self._now_ns = ev.trigger_ns
            fired.append(ev)
            if ev.callback is not None:
                ev.callback(ev)
            if ev.interval_ns > 0 and ev.name not in self._cancelled:
                heapq.heappush(
                    self._heap,
                    TimeEvent(
                        ev.trigger_ns + ev.interval_ns,
                        ev.name,
                        ev.callback,
                        ev.interval_ns,
                    ),
                )
        self._now_ns = to_time_ns
        return fired


class LiveClock(Clock):
    """Real-time wall-clock implementation for live trading."""

    def __init__(self) -> None:
        self._timers: dict[str, TimeEvent] = {}

    def timestamp_ns(self) -> int:
        return time.time_ns()

    def set_time_alert_ns(
        self,
        name: str,
        alert_time_ns: int,
        callback: Callable[[TimeEvent], None] | None = None,
    ) -> None:
        self._timers[name] = TimeEvent(alert_time_ns, name, callback, 0)

    def set_timer_ns(
        self,
        name: str,
        interval_ns: int,
        callback: Callable[[TimeEvent], None] | None = None,
    ) -> None:
        if interval_ns <= 0:
            raise ValueError("interval_ns must be positive")
        self._timers[name] = TimeEvent(
            self.timestamp_ns() + interval_ns, name, callback, interval_ns
        )

    def cancel_timer(self, name: str) -> None:
        self._timers.pop(name, None)

    def poll_due(self) -> list[TimeEvent]:
        """Check and fire any due timers in the live event loop."""
        now = self.timestamp_ns()
        fired: list[TimeEvent] = []
        for name in list(self._timers):
            ev = self._timers.get(name)
            if ev is None or ev.trigger_ns > now:
                continue
            fired.append(ev)
            if ev.interval_ns > 0:
                self._timers[name] = TimeEvent(
                    now + ev.interval_ns, name, ev.callback, ev.interval_ns
                )
            else:
                self._timers.pop(name, None)
            if ev.callback is not None:
                ev.callback(ev)
        return fired
