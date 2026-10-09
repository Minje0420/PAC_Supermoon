"""단일 슬롯 mailbox (최신 값만 유지).

다이어그램의 "Sequence 수신 버퍼 (받았을 때 이전 값은 폐기, 마지막 값 기억)" 에 해당.
수신 스레드(비RT)와 1kHz RT 루프 사이의 유일한 연결점이다.

- put()  : 새 값으로 덮어쓴다. 큐가 쌓이지 않으므로 RT 루프가 밀려도 오래된 청크를 보지 않는다.
- take() : 값을 꺼내고 슬롯을 비운다. 없으면 None.

C++ 포팅 시에는 std::atomic<T*> 의 exchange 로 바꾸면 된다 (여기서는 GIL + 짧은 Lock).
"""

from __future__ import annotations

import threading
from typing import Generic, Optional, TypeVar

T = TypeVar("T")


class Mailbox(Generic[T]):
    __slots__ = ("_slot", "_lock", "_dropped", "_received")

    def __init__(self) -> None:
        self._slot: Optional[T] = None
        self._lock = threading.Lock()
        self._dropped = 0  # RT 루프가 보기 전에 덮어써진 횟수
        self._received = 0

    def put(self, item: T) -> None:
        with self._lock:
            if self._slot is not None:
                self._dropped += 1
            self._slot = item
            self._received += 1

    def take(self) -> Optional[T]:
        with self._lock:
            item, self._slot = self._slot, None
        return item

    def peek(self) -> Optional[T]:
        with self._lock:
            return self._slot

    @property
    def stats(self) -> tuple[int, int]:
        """(수신 수, 덮어써서 버린 수)"""
        with self._lock:
            return self._received, self._dropped
