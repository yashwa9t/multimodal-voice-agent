"""A tiny in-process publish/subscribe event bus (one per client session).

`publish()` is synchronous and never blocks: each subscriber has its own
asyncio.Queue, so a slow consumer can never stall a fast producer such as the
audio ingestion path.
"""
from __future__ import annotations

import asyncio
from typing import Generic, TypeVar

from .events import Event

E = TypeVar("E", bound=Event)


class Subscription(Generic[E]):
    def __init__(self, bus: "EventBus", types: tuple[type[Event], ...]):
        self._bus = bus
        self.types = types
        self.queue: asyncio.Queue[Event] = asyncio.Queue()

    def __aiter__(self) -> "Subscription[E]":
        return self

    async def __anext__(self) -> Event:
        return await self.queue.get()

    async def get(self, timeout: float | None = None) -> Event | None:
        """Next event, or None after `timeout` seconds."""
        if timeout is None:
            return await self.queue.get()
        try:
            return await asyncio.wait_for(self.queue.get(), timeout)
        except asyncio.TimeoutError:
            return None

    def close(self) -> None:
        self._bus.unsubscribe(self)


class EventBus:
    def __init__(self) -> None:
        self._subs: list[Subscription] = []

    def subscribe(self, *types: type[Event]) -> Subscription:
        sub = Subscription(self, types or (Event,))
        self._subs.append(sub)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        if sub in self._subs:
            self._subs.remove(sub)

    def publish(self, event: Event) -> None:
        for sub in self._subs:
            if isinstance(event, sub.types):
                sub.queue.put_nowait(event)
