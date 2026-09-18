"""모니터 프레임 (제어 계층 -> 외부 관찰자).

제어 계층이 HAL 로 내보내는 목표 EE pose 와, 각 모듈이 그 순간 넘기고 있는 값을
그대로 흘려보내는 통로다. 제어에는 관여하지 않는다.

    제어 계층 ──목표 EE pose + EEF──▶ HAL ──▶ 로봇
              └─(같은 값 + 모듈 상태)─▶ 모니터 (이 프레임)

**여기만 JSON 을 쓴다.** 제어 경로(ActionChunk / StateSnapshot)는 고정 크기 바이너리다.
관찰 경로는 50 Hz 이고 필드가 계속 늘어나므로, 사람이 읽을 수 있고 확장이 쉬운 쪽을 택했다.
(`nc` 나 브라우저로 그냥 들여다볼 수 있다는 것도 디버깅에서 실익이 크다.)

두 가지 프레임
    type="state"  매 50 Hz. 목표/측정 pose + 모듈별 현재 값.
    type="chunk"  청크가 채택될 때마다. 그 청크의 액션 시퀀스를 절대 좌표로.
                  t_obs(추론 시작 시각)와 anchor 가 같이 실려서,
                  "AI 가 언제 어디를 보고 만든 명령인지" 를 그림에 찍을 수 있다.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import numpy as np

from ..geometry.se3 import Pose, log_so3

TYPE_STATE = "state"
TYPE_CHUNK = "chunk"


def encode(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def decode(buf: bytes) -> Dict[str, Any]:
    return json.loads(buf.decode("utf-8"))


def _pose6(p: Pose) -> list:
    """[x, y, z, rx, ry, rz] — 위치 m, 회전은 회전벡터 rad."""
    w = log_so3(p.q)
    return [round(float(v), 6) for v in (p.p[0], p.p[1], p.p[2], w[0], w[1], w[2])]


def state_frame(**kw: Any) -> Dict[str, Any]:
    kw["type"] = TYPE_STATE
    return kw


def chunk_frame(track, chunk, now_ns: int, skipped: float, anchor_pose: Pose) -> Dict[str, Any]:
    knots = []
    for p, q in zip(track.pos, track.quat):
        w = log_so3(q)
        knots.append([round(float(p[0]), 6), round(float(p[1]), 6), round(float(p[2]), 6), round(float(w[2]), 5)])
    return {
        "type": TYPE_CHUNK,
        "seq": int(track.seq_id),
        "snap": int(track.snap_id),
        "policy": int(track.policy_id),
        "t_obs_ns": int(chunk.t_obs_ns),      # AI 가 이미지를 본 시각 (추론 시작)
        "t_recv_ns": int(now_ns),             # 제어 계층에 도착한 시각
        "t_anchor_ns": int(track.anchor_time_ns),  # 증분 delta 의 기준 시각
        "anchor_mode": int(chunk.anchor_mode),
        "anchor": _pose6(anchor_pose),
        "dt_ms": round(track.dt_ns / 1e6, 2),
        "skip": round(float(skipped), 2),
        "n": int(track.n),
        "knots": knots,                       # 절대 좌표 (x, y, z, yaw)
    }


def pose_to_list(pose: Pose) -> list:
    return _pose6(pose)


def vec_mm(v: np.ndarray) -> float:
    return round(float(np.linalg.norm(v)) * 1e3, 4)
