"""같은 프로세스 안에서 바로 전달하는 전송 (테스트/데모용).

ZeroMQ 없이도 전체 파이프라인을 돌려볼 수 있게 한다.
LoopbackBus 하나를 Publisher/Receiver 가 공유한다.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional

from .base import Publisher, Receiver


class LoopbackBus:
    def __init__(self) -> None:
        self._subs: List[Callable[[bytes, int], None]] = []
        self._lock = threading.Lock()

    def subscribe(self, cb: Callable[[bytes, int], None]) -> None:
        with self._lock:
            self._subs.append(cb)

    def unsubscribe(self, cb: Callable[[bytes, int], None]) -> None:
        with self._lock:
            if cb in self._subs:
                self._subs.remove(cb)

    def publish(self, payload: bytes, t_ns: Optional[int] = None) -> None:
        t = time.monotonic_ns() if t_ns is None else t_ns
        with self._lock:
            subs = list(self._subs)
        for cb in subs:
            cb(payload, t)


class LoopbackPublisher(Publisher):
    def __init__(self, bus: LoopbackBus) -> None:
        self._bus = bus

    def send(self, payload: bytes) -> None:
        self._bus.publish(payload)

    def close(self) -> None:  # pragma: no cover - nothing to release
        pass


class LoopbackReceiver(Receiver):
    def __init__(self, bus: LoopbackBus) -> None:
        self._bus = bus
        self._cb: Optional[Callable[[bytes, int], None]] = None

    def start(self, on_message: Callable[[bytes, int], None]) -> None:
        self._cb = on_message
        self._bus.subscribe(on_message)

    def stop(self) -> None:
        if self._cb is not None:
            self._bus.unsubscribe(self._cb)
            self._cb = None
