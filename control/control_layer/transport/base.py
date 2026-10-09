"""전송 계층 인터페이스.

같은 PC / 다른 PC 를 같은 코드로 다루기 위해 엔드포인트 문자열만 바꾸면 되게 한다.
    같은 PC : "ipc:///tmp/pac2026_action"
    다른 PC : "tcp://192.168.0.10:5556"

구현체
    zmq_transport.py : 실제 통신 (ZeroMQ)
    loopback.py      : 같은 프로세스 안에서 직접 전달 (테스트/데모용, 의존성 없음)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable


class Receiver(ABC):
    """바이트 메시지를 받아 콜백으로 넘기는 수신기 (비RT 스레드에서 동작)."""

    @abstractmethod
    def start(self, on_message: Callable[[bytes, int], None]) -> None:
        """on_message(payload, t_recv_ns) 를 등록하고 수신을 시작한다."""

    @abstractmethod
    def stop(self) -> None: ...


class Publisher(ABC):
    @abstractmethod
    def send(self, payload: bytes) -> None: ...

    @abstractmethod
    def close(self) -> None: ...
