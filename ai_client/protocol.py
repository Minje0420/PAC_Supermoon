"""AI 노드 <-> 제어 계층 규약 — 제어 계층(control/control_layer/protocol)을 그대로 쓴다.

예전 AI 저장소(pac2026_dataset)는 제어 저장소를 import하지 않으려고 이 규약을 복사해 두었는데, 클라이언트
저장소에서는 두 계층이 한 곳에 있으므로 복사본 없이 원본 하나만 쓴다(규약이 어긋날 수 없다).
"""

from __future__ import annotations

import sys
from pathlib import Path

_CONTROL = Path(__file__).resolve().parents[1] / "control"
if str(_CONTROL) not in sys.path:
    sys.path.insert(0, str(_CONTROL))

from control_layer.protocol.chunk_codec import decode_chunk, encode_chunk  # noqa: E402
from control_layer.protocol.messages import (  # noqa: E402
    MAX_STEPS,
    ActionChunk,
    AnchorMode,
    CommitTrajectory,
    ControlMode,
    StateSnapshot,
)
from control_layer.protocol.snapshot_codec import decode_snapshot, encode_snapshot  # noqa: E402

__all__ = [
    "MAX_STEPS", "ActionChunk", "AnchorMode", "CommitTrajectory", "ControlMode", "StateSnapshot",
    "encode_chunk", "decode_chunk", "encode_snapshot", "decode_snapshot",
]
