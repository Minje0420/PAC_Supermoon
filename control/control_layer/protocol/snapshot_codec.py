"""StateSnapshot 바이너리 직렬화 (제어 계층 -> AI 추론 계층).

레이아웃
    <I  version
    <I  struct_size
    <Q  snap_id
    <q  t_meas_ns
    <B  mode
    <q  commit_t_start_ns
    <I  commit_dt_ns
    <H  commit_n
    <q  t_infer_hat_ns
    <q  jitter_ns
    measured      : 7 * float64
    commit_poses  : MAX_COMMIT * 7 * float64
"""

from __future__ import annotations

import struct

import numpy as np

from .messages import (
    MAX_COMMIT,
    PROTOCOL_VERSION,
    CommitTrajectory,
    ControlMode,
    StateSnapshot,
)

_HEADER_FMT = "<IIQqBqIHqq"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)

_POSE_BYTES = 7 * 8
SNAPSHOT_SIZE = _HEADER_SIZE + _POSE_BYTES + MAX_COMMIT * _POSE_BYTES


class DecodeError(ValueError):
    pass


def encode_snapshot(snap: StateSnapshot) -> bytes:
    m = snap.commit.n
    if m > MAX_COMMIT:
        raise ValueError(f"commit n {m} > MAX_COMMIT {MAX_COMMIT}")
    poses = np.zeros((MAX_COMMIT, 7), dtype="<f8")
    if m:
        poses[:m] = snap.commit.poses
    header = struct.pack(
        _HEADER_FMT,
        snap.version,
        SNAPSHOT_SIZE,
        snap.snap_id,
        snap.t_meas_ns,
        int(snap.mode),
        snap.commit.t_start_ns,
        snap.commit.dt_ns,
        m,
        snap.t_infer_hat_ns,
        snap.jitter_ns,
    )
    return header + np.asarray(snap.measured, dtype="<f8").tobytes() + poses.tobytes()


def decode_snapshot(buf: bytes) -> StateSnapshot:
    if len(buf) != SNAPSHOT_SIZE:
        raise DecodeError(f"size {len(buf)} != {SNAPSHOT_SIZE}")
    (version, struct_size, snap_id, t_meas_ns, mode, c_start, c_dt, c_n, t_infer, jitter) = struct.unpack_from(
        _HEADER_FMT, buf, 0
    )
    if version != PROTOCOL_VERSION:
        raise DecodeError(f"protocol version {version} != {PROTOCOL_VERSION}")
    if struct_size != SNAPSHOT_SIZE:
        raise DecodeError(f"struct_size {struct_size} != {SNAPSHOT_SIZE}")
    off = _HEADER_SIZE
    measured = np.array(np.frombuffer(buf, dtype="<f8", count=7, offset=off), dtype=float)
    off += _POSE_BYTES
    poses = np.frombuffer(buf, dtype="<f8", count=MAX_COMMIT * 7, offset=off).reshape(MAX_COMMIT, 7)
    return StateSnapshot(
        snap_id=snap_id,
        t_meas_ns=t_meas_ns,
        measured=measured,
        commit=CommitTrajectory(t_start_ns=c_start, dt_ns=c_dt, poses=np.array(poses[:c_n], dtype=float)),
        t_infer_hat_ns=t_infer,
        jitter_ns=jitter,
        mode=ControlMode(mode),
        version=version,
    )
