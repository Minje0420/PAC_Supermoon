"""ZeroMQ 전송.

PUB/SUB + ZMQ_CONFLATE=1
    CONFLATE 는 큐에 최신 메시지 하나만 남기고 나머지를 버린다.
    다이어그램의 "받았을 때 이전 값은 폐기" 와 정확히 같은 동작이라 그대로 쓴다.
    (CONFLATE 는 멀티파트를 지원하지 않는다. 청크는 어차피 단일 프레임 고정 크기라 문제없다.)

엔드포인트만 바꾸면 같은 PC / 다른 PC 모두 동작한다.
    ipc:///tmp/...   (같은 PC, 유닉스 소켓)
    tcp://host:port  (다른 PC)
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

import zmq

from .base import Publisher, Receiver

_DEFAULT_TIMEOUT_MS = 100


class ZmqPublisher(Publisher):
    def __init__(self, endpoint: str, bind: bool = True, conflate: bool = True) -> None:
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.PUB)
        if conflate:
            self._sock.setsockopt(zmq.CONFLATE, 1)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.bind(endpoint) if bind else self._sock.connect(endpoint)
        # PUB 소켓은 연결 직후 잠깐 메시지를 버린다(slow joiner). 기동 시 한 번만 기다린다.
        time.sleep(0.2)

    def send(self, payload: bytes) -> None:
        self._sock.send(payload, copy=False)

    def close(self) -> None:
        self._sock.close(0)


class ZmqReceiver(Receiver):
    def __init__(self, endpoint: str, bind: bool = False, conflate: bool = True) -> None:
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.SUB)
        if conflate:
            self._sock.setsockopt(zmq.CONFLATE, 1)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.setsockopt(zmq.RCVTIMEO, _DEFAULT_TIMEOUT_MS)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.bind(endpoint) if bind else self._sock.connect(endpoint)
        self._thread: Optional[threading.Thread] = None
        self._running = threading.Event()

    def start(self, on_message: Callable[[bytes, int], None]) -> None:
        self._running.set()
        self._thread = threading.Thread(target=self._loop, args=(on_message,), daemon=True, name="zmq-rx")
        self._thread.start()

    def _loop(self, on_message: Callable[[bytes, int], None]) -> None:
        while self._running.is_set():
            try:
                payload = self._sock.recv()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break
            on_message(payload, time.monotonic_ns())

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sock.close(0)
