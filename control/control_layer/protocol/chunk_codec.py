"""ActionChunk 바이너리 직렬화.

고정 크기 구조체로 직렬화한다.
- RT 쪽에서 파싱할 때 메모리 할당이 없도록
- 다른 PC 로 확장해도 그대로 쓰도록 (고정폭 타입 + 패딩 없음 + 리틀엔디안)

레이아웃 (C 의 #pragma pack(1) 과 동일)
    <I  version
    <I  struct_size
    <Q  seq_id
    <Q  snap_id
    <q  t_obs_ns
    <B  anchor_mode
    <H  policy_id
    <I  dt_ns
    <H  n_steps
    steps[MAX_STEPS] : 각 49 byte = 6*float64 + uint8
"""

from __future__ import annotations

import struct

import numpy as np

from .messages import MAX_STEPS, PROTOCOL_VERSION, ActionChunk, AnchorMode

_HEADER_FMT = "<IIQQqBHIH"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)  # 41

STEP_DTYPE = np.dtype([("d", "<f8", (6,)), ("eef", "u1")])  # packed, 49 byte
STEP_SIZE = STEP_DTYPE.itemsize

CHUNK_SIZE = _HEADER_SIZE + MAX_STEPS * STEP_SIZE


class DecodeError(ValueError):
    pass


def encode_chunk(chunk: ActionChunk) -> bytes:
    n = chunk.n_steps
    if n > MAX_STEPS:
        raise ValueError(f"n_steps {n} > MAX_STEPS {MAX_STEPS}")
    body = np.zeros(MAX_STEPS, dtype=STEP_DTYPE)
    if n:
        body["d"][:n] = chunk.steps
        body["eef"][:n] = chunk.eef
    header = struct.pack(
        _HEADER_FMT,
        chunk.version,
        CHUNK_SIZE,
        chunk.seq_id,
        chunk.snap_id,
        chunk.t_obs_ns,
        int(chunk.anchor_mode),
        chunk.policy_id,
        chunk.dt_ns,
        n,
    )
    return header + body.tobytes()


def decode_chunk(buf: bytes) -> ActionChunk:
    if len(buf) != CHUNK_SIZE:
        raise DecodeError(f"size {len(buf)} != {CHUNK_SIZE}")
    (version, struct_size, seq_id, snap_id, t_obs_ns, anchor_mode, policy_id, dt_ns, n) = struct.unpack_from(
        _HEADER_FMT, buf, 0
    )
    if version != PROTOCOL_VERSION:
        raise DecodeError(f"protocol version {version} != {PROTOCOL_VERSION}")
    if struct_size != CHUNK_SIZE:
        raise DecodeError(f"struct_size {struct_size} != {CHUNK_SIZE}")
    if n > MAX_STEPS:
        raise DecodeError(f"n_steps {n} > {MAX_STEPS}")
    body = np.frombuffer(buf, dtype=STEP_DTYPE, count=MAX_STEPS, offset=_HEADER_SIZE)
    return ActionChunk(
        seq_id=seq_id,
        snap_id=snap_id,
        t_obs_ns=t_obs_ns,
        anchor_mode=AnchorMode(anchor_mode),
        policy_id=policy_id,
        dt_ns=dt_ns,
        steps=np.array(body["d"][:n], dtype=float),
        eef=np.array(body["eef"][:n], dtype=np.uint8),
        version=version,
    )
