"""청크 -> 절대 목표 궤적(Track) 변환 + 시간축 샘플링.

증분 delta 를 받는 즉시 (비RT 수신 스레드에서) 누적 절대 궤적으로 한 번 바꿔둔다.
    p_k = p_{k-1} + dp_k
    R_k = Exp(omega_k) @ R_{k-1}         <- 회전은 더하는 게 아니라 곱한다
이렇게 해두면 RT 루프에서 '건너뛰기'가 그냥 인덱싱이 되고, 증분의 단점(앞 스텝 합산)이 사라진다.

시간축
    knot k 의 시각 = anchor_time_ns + k * dt_ns     (k = 0..N, knot 0 = anchor)
    sample(t) 의 t 는 이 궤적의 로컬 시간(= play time). 벽시계 시간이 아니다.
    감속 재생(DRAINING) 때문에 둘을 분리한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.se3 import Pose, exp_so3, log_so3, quat_conj, quat_mul, quat_normalize, slerp
from ..protocol.messages import ActionChunk

NS = 1e-9


@dataclass
class TrackSample:
    pose: Pose
    lin_vel: np.ndarray  # m/s   (월드)
    ang_vel: np.ndarray  # rad/s (월드)
    eef: int


class ChunkTrack:
    """한 청크로부터 만들어진 절대 목표 궤적."""

    def __init__(self, chunk: ActionChunk, anchor: Pose, anchor_time_ns: int, anchor_eef: int = 0):
        n = chunk.n_steps
        self.seq_id = chunk.seq_id
        self.snap_id = chunk.snap_id
        # E2E 지연 측정용: 이 궤적이 어느 관측에서 나왔는지 들고 다닌다
        self.t_obs_ns = int(chunk.t_obs_ns)
        self.t_recv_ns = int(chunk.t_recv_ns or chunk.t_obs_ns)
        self.policy_id = chunk.policy_id
        self.anchor_time_ns = int(anchor_time_ns)
        self.dt_ns = int(chunk.dt_ns)
        self.dt_s = self.dt_ns * NS
        self.n = n

        self.pos = np.zeros((n + 1, 3))
        self.quat = np.zeros((n + 1, 4))
        self.eef = np.zeros(n + 1, dtype=np.uint8)

        self.pos[0] = anchor.p
        self.quat[0] = quat_normalize(anchor.q)
        self.eef[0] = anchor_eef
        for k in range(n):
            self.pos[k + 1] = self.pos[k] + chunk.steps[k, :3]
            self.quat[k + 1] = quat_normalize(quat_mul(exp_so3(chunk.steps[k, 3:6]), self.quat[k]))
            self.eef[k + 1] = chunk.eef[k]

        # knot 사이의 각속도 (piecewise constant), 위치 속도는 Catmull-Rom 미분으로 구한다
        self._ang = np.zeros((max(n, 1), 3))
        for k in range(n):
            self._ang[k] = log_so3(quat_mul(self.quat[k + 1], quat_conj(self.quat[k]))) / self.dt_s

    # ------------------------------------------------------------------
    @property
    def duration_s(self) -> float:
        return self.n * self.dt_s

    def end_time_ns(self) -> int:
        return self.anchor_time_ns + self.n * self.dt_ns

    def remaining_s(self, play_t_ns: int) -> float:
        return max(0.0, (self.end_time_ns() - play_t_ns) * NS)

    def phase(self, play_t_ns: int) -> float:
        """knot 단위 위상 u. 0 = anchor, n = 끝."""
        return (play_t_ns - self.anchor_time_ns) / self.dt_ns

    # ------------------------------------------------------------------
    def _knot(self, i: int) -> np.ndarray:
        return self.pos[int(np.clip(i, 0, self.n))]

    def sample(self, play_t_ns: int) -> TrackSample:
        """로컬 시각 play_t_ns 에서의 목표 pose / 속도 / EEF 신호.

        위치: Catmull-Rom 3차 보간 (C1 연속 -> 속도가 튀지 않음)
        자세: 인접 knot 간 slerp
        EEF: **가장 최근에 도달한 knot 의 값**.
             건너뛰기를 해도 건너뛴 구간의 마지막 상태가 반영된다.
        """
        if self.n == 0:
            return TrackSample(Pose(self.pos[0].copy(), self.quat[0].copy()), np.zeros(3), np.zeros(3), int(self.eef[0]))

        u = self.phase(play_t_ns)
        u_c = float(np.clip(u, 0.0, self.n))
        k = int(np.floor(u_c))
        if k >= self.n:
            k = self.n - 1
        f = u_c - k

        p0, p1 = self._knot(k), self._knot(k + 1)
        pm1, p2 = self._knot(k - 1), self._knot(k + 2)
        # Catmull-Rom tangent
        m0 = 0.5 * (p1 - pm1)
        m1 = 0.5 * (p2 - p0)
        f2, f3 = f * f, f * f * f
        h00 = 2 * f3 - 3 * f2 + 1
        h10 = f3 - 2 * f2 + f
        h01 = -2 * f3 + 3 * f2
        h11 = f3 - f2
        p = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
        # 미분 (구간 파라미터 f 에 대한 미분 / dt = 속도)
        dh00 = 6 * f2 - 6 * f
        dh10 = 3 * f2 - 4 * f + 1
        dh01 = -6 * f2 + 6 * f
        dh11 = 3 * f2 - 2 * f
        v = (dh00 * p0 + dh10 * m0 + dh01 * p1 + dh11 * m1) / self.dt_s

        q = slerp(self.quat[k], self.quat[k + 1], f)
        w = self._ang[k].copy()

        # 궤적 끝을 넘어서면 정지 상태로 고정 (외삽 금지)
        if u >= self.n:
            p = self.pos[self.n].copy()
            q = self.quat[self.n].copy()
            v = np.zeros(3)
            w = np.zeros(3)
        elif u <= 0.0:
            p = self.pos[0].copy()
            q = self.quat[0].copy()
            v = np.zeros(3)
            w = np.zeros(3)

        # 지금 실행 중인 스텝의 신호를 쓴다 (스텝 k 의 신호는 구간 (k, k+1] 동안 유효).
        # 건너뛰었을 때도 '건너뛴 구간의 마지막 상태'가 자연히 반영된다.
        eef_idx = int(np.clip(np.ceil(u_c - 1e-9), 0, self.n))
        return TrackSample(Pose(p, q), v, w, int(self.eef[eef_idx]))

    def sample_pose(self, play_t_ns: int) -> Pose:
        return self.sample(play_t_ns).pose
