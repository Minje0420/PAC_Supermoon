"""AI 추론 계층 <-> 제어 계층 메시지 정의.

PDF 규약
--------
- Action sequence 는 EEF delta 로 통일한다.
- EEF 신호 = (dx, dy, dz, droll, dpitch, dyaw + EEF 동작 신호 0/1)

여기서 확정한 세부 규약
----------------------
- delta 는 **직전 스텝 기준 증분**.  스텝 k 는 스텝 k-1 의 목표에서의 변위.
      p_k = p_{k-1} + dp_k
      R_k = Exp(omega_k) @ R_{k-1}        (월드 좌표계, 왼쪽 곱)
  스텝 0 의 기준(anchor)은 anchor_mode 가 정한다.
- (droll, dpitch, dyaw) 는 **회전 벡터** (axis-angle, rad) 로 해석한다. rpy 아님.
- 단위: 위치 m, 회전 rad, 시각 ns (CLOCK_MONOTONIC).
- 증분이라 스텝이 하나라도 빠지면 뒤가 전부 틀어진다.
  따라서 청크는 반드시 한 메시지로 통째로(원자적으로) 주고받는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

PROTOCOL_VERSION = 1

MAX_STEPS = 64  # 청크 한 개의 최대 스텝 수
MAX_COMMIT = 64  # 스냅샷이 실어보내는 약속 궤적의 최대 점 개수


class AnchorMode(IntEnum):
    """청크의 스텝 0 이 어느 pose 를 기준으로 하는가."""

    OBS_POSE = 0  # t_obs 시점의 측정 pose (제어 계층이 pose 이력에서 조회)
    COMMIT_END = 1  # 스냅샷의 commit_end 시점 예정 pose (AI 가 미래를 기준으로 계획)


class ControlMode(IntEnum):
    """제어 계층 상태. 스냅샷에 실어 AI 계층에 알려준다."""

    IDLE = 0
    TRACKING = 1
    DRAINING = 2  # 버퍼 고갈 -> 시간축을 늘려 감속 중
    HOLDING = 3  # 정지, 마지막 명령 pose 유지
    FAULT = 4


@dataclass
class ActionChunk:
    """AI 추론 계층 -> 제어 계층."""

    seq_id: int = 0  # 단조 증가
    snap_id: int = 0  # 기준으로 삼은 StateSnapshot
    t_obs_ns: int = 0  # 사용한 이미지의 촬영 시각
    anchor_mode: AnchorMode = AnchorMode.OBS_POSE
    policy_id: int = 0  # config/chunk_policy.json 의 정책 선택
    dt_ns: int = 33_333_333  # 스텝 간격
    # (N, 6) 증분 delta: dx dy dz | rx ry rz
    steps: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))
    # (N,) EEF 동작 신호 0/1
    eef: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    version: int = PROTOCOL_VERSION
    # 수신 시각. 송신 측은 채우지 않고 제어 계층 수신 스레드가 기록한다.
    t_recv_ns: int = 0

    @property
    def n_steps(self) -> int:
        return int(self.steps.shape[0])

    @property
    def duration_ns(self) -> int:
        return self.n_steps * self.dt_ns


@dataclass
class CommitTrajectory:
    """'이 시각까지는 반드시 이대로 실행한다'는 약속 궤적.

    AI 계층은 이걸 보고 추론이 끝났을 때 로봇이 어디 있을지 알 수 있다.
    """

    t_start_ns: int = 0
    dt_ns: int = 10_000_000  # 10 ms 간격 샘플
    poses: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))  # (M, 7)

    @property
    def n(self) -> int:
        return int(self.poses.shape[0])

    @property
    def t_end_ns(self) -> int:
        return self.t_start_ns + max(0, self.n - 1) * self.dt_ns


@dataclass
class StateSnapshot:
    """제어 계층 -> AI 추론 계층.

    AI 는 이 스냅샷을 입력으로 받아 추론하고, 결과 청크에 snap_id 를 되돌려준다.
    그래야 제어 계층이 '이 청크가 무엇을 전제로 만들어졌는지' 알 수 있다.
    """

    snap_id: int = 0
    t_meas_ns: int = 0  # 측정 시각
    measured: np.ndarray = field(default_factory=lambda: np.zeros(7))  # EEF pose (7,)
    commit: CommitTrajectory = field(default_factory=CommitTrajectory)
    t_infer_hat_ns: int = 0  # 추정 추론 지연 (p95)
    jitter_ns: int = 0
    mode: ControlMode = ControlMode.IDLE
    version: int = PROTOCOL_VERSION

    @property
    def commit_end_ns(self) -> int:
        return self.commit.t_end_ns
