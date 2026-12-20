"""Single-threaded MessageBus with pub/sub topics and queued command endpoints
(inspired by NautilusTrader's MessageBus + MessagingSwitchboard).
"""

from __future__ import annotations

from collections import defaultdict, deque
from fnmatch import fnmatchcase
from typing import Any, Callable


Handler = Callable[[Any], None]


class MessageBus:
    """Intra-process event bus separating pub/sub events from queued commands."""

    def __init__(self) -> None:
        self._subscriptions: dict[str, list[Handler]] = defaultdict(list)
        self._endpoints: dict[str, Handler] = {}
        self._command_queue: deque[tuple[str, Any]] = deque()
        self._draining = False

    def subscribe(self, pattern: str, handler: Handler) -> None:
        handlers = self._subscriptions[pattern]
        if handler not in handlers:
            handlers.append(handler)

    def unsubscribe(self, pattern: str, handler: Handler) -> None:
        handlers = self._subscriptions.get(pattern)
        if handlers and handler in handlers:
            handlers.remove(handler)

    def register(self, endpoint: str, handler: Handler) -> None:
        self._endpoints[endpoint] = handler

    def publish(self, topic: str, event: Any) -> None:
        """Publish an event to all matching exact and wildcard topic subscriptions."""
        matched: list[Handler] = []
        for pattern, handlers in self._subscriptions.items():
            if pattern == topic or ("*" in pattern and fnmatchcase(topic, pattern)):
                matched.extend(handlers)
        for handler in matched:
            handler(event)

    def send(self, endpoint: str, command: Any) -> None:
        """Queue a command for point-to-point dispatch (prevents callback re-entrancy)."""
        self._command_queue.append((endpoint, command))

    def send_now(self, endpoint: str, command: Any) -> None:
        """Direct synchronous dispatch to a named endpoint."""
        handler = self._endpoints.get(endpoint)
        if handler is None:
            raise KeyError(f"Unknown MessageBus endpoint: {endpoint!r}")
        handler(command)

    def drain_commands(self) -> int:
        """Drain all queued commands in FIFO order (safe against nested enqueueing)."""
        if self._draining:
            return 0
        self._draining = True
        processed = 0
        try:
            while self._command_queue:
                endpoint, cmd = self._command_queue.popleft()
                self.send_now(endpoint, cmd)
                processed += 1
        finally:
            self._draining = False
        return processed
