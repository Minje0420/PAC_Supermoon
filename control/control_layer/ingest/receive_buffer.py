"""Sequence 수신 버퍼 (다이어그램 제어 계층의 첫 블록).

비RT 수신 스레드에서:
    바이트 수신 -> 디코드 -> 1차 검증 -> Mailbox 에 최신 값으로 덮어쓰기
RT 루프에서:
    poll() 로 꺼내 쓴다. 없으면 None.

"받았을 때 이전 값은 폐기, 마지막 값 기억" 이 Mailbox 의 동작 그대로다.
RT 루프가 한 주기 밀려도 오래된 청크가 쌓이지 않는다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

from ..policy import PolicyTable
from ..protocol.chunk_codec import DecodeError, decode_chunk
from ..protocol.messages import ActionChunk
from ..transport.base import Receiver
from ..transport.mailbox import Mailbox
from .validator import ChunkValidator


@dataclass
class IngestStats:
    received: int = 0
    decode_error: int = 0
    rejected: Dict[str, int] = field(default_factory=dict)
    accepted: int = 0


class ChunkReceiveBuffer:
    def __init__(self, receiver: Receiver, policies: PolicyTable, validator: Optional[ChunkValidator] = None) -> None:
        self._receiver = receiver
        self._policies = policies
        self.validator = validator or ChunkValidator()
        self._mailbox: Mailbox[ActionChunk] = Mailbox()
        self.stats = IngestStats()

    # ------------------------------------------------------------------
    def start(self) -> None:
        self._receiver.start(self._on_message)

    def stop(self) -> None:
        self._receiver.stop()

    def _on_message(self, payload: bytes, t_recv_ns: int) -> None:
        self.stats.received += 1
        try:
            chunk = decode_chunk(payload)
        except (DecodeError, ValueError):
            self.stats.decode_error += 1
            return
        chunk.t_recv_ns = t_recv_ns
        policy = self._policies.get(chunk.policy_id)
        verdict = self.validator.project_rotation(chunk)
        if verdict.ok:
            verdict = self.validator.check_chunk(chunk, t_recv_ns, policy)
        if not verdict.ok:
            self.stats.rejected[verdict.reason] = self.stats.rejected.get(verdict.reason, 0) + 1
            return
        self.stats.accepted += 1
        self._mailbox.put(chunk)

    # ------------------------------------------------------------------
    def poll(self) -> Optional[ActionChunk]:
        """RT 루프에서 호출. 새 청크가 있으면 돌려주고 슬롯을 비운다."""
        return self._mailbox.take()

    def inject(self, chunk: ActionChunk, t_recv_ns: Optional[int] = None) -> None:
        """테스트용: 전송 계층을 거치지 않고 직접 밀어넣는다."""
        from ..protocol.chunk_codec import encode_chunk

        self._on_message(encode_chunk(chunk), t_recv_ns if t_recv_ns is not None else time.monotonic_ns())

    @property
    def mailbox_stats(self) -> tuple[int, int]:
        return self._mailbox.stats
