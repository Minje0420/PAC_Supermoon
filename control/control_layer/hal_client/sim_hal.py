"""시뮬레이션 HAL (실로봇 없이 제어 계층을 검증하기 위한 것).

실로봇의 추종 특성을 아주 단순하게 흉내낸다.
    - 명령이 들어가고 실제로 반영되기까지의 지연 (delay_ms)
    - 1차 지연 추종 (tau_s) -> 추적 오차가 생긴다
    - 측정 노이즈 (noise_m)

이 추적 오차 덕분에 "AI 가 본 pose"와 "실제 pose"가 자연스럽게 벌어지고,
제어 계층의 anchor / 블렌딩 동작을 제대로 시험할 수 있다.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..geometry.se3 import Pose, pose_interp, quat_normalize
from .base import HalClient, RobotCapabilities, RobotState

NS = 1e-9


@dataclass
class SimParams:
    delay_ms: float = 5.0
    tau_s: float = 0.02  # 1차 지연 시정수 (클수록 많이 뒤처짐)
    noise_m: float = 0.0
    seed: int = 0


class SimHal(HalClient):
    def __init__(self, initial: Pose | None = None, params: SimParams | None = None) -> None:
        self.p = params or SimParams()
        self.actual = (initial or Pose()).copy()
        self._queue: deque[tuple[int, Pose]] = deque()
        self._last_t_ns: int | None = None
        self._rng = np.random.default_rng(self.p.seed)
        self.eef = 0
        self.target = self.actual.copy()

    # ------------------------------------------------------------------
    def capabilities(self) -> RobotCapabilities:
        return RobotCapabilities(
            name="sim-robot",
            dof=6,
            control_mode="pose",
            supports_force=False,          # 힘 추정 없음 -> Admittance 는 자동으로 꺼진다
            v_max=0.30, a_max=3.0, w_max=2.0, alpha_max=20.0,
            workspace_min=(-0.5, -0.5, -0.05),
            workspace_max=(0.5, 0.5, 0.6),
            control_period_ns=1_000_000,
            eef_type="binary",
        )

    def send_target(self, now_ns: int, pose: Pose, eef: int) -> None:
        self._queue.append((now_ns + int(self.p.delay_ms * 1e6), pose.copy()))
        self.eef = eef

    def read_state(self, now_ns: int) -> RobotState:
        # 지연 큐에서 유효한 명령을 꺼낸다
        while self._queue and self._queue[0][0] <= now_ns:
            _, self.target = self._queue.popleft()

        dt = 0.0 if self._last_t_ns is None else (now_ns - self._last_t_ns) * NS
        self._last_t_ns = now_ns
        if dt > 0.0:
            a = float(np.clip(dt / max(self.p.tau_s, 1e-6), 0.0, 1.0))
            self.actual = pose_interp(self.actual, self.target, a)
            self.actual.q = quat_normalize(self.actual.q)

        meas = self.actual.copy()
        if self.p.noise_m > 0.0:
            meas.p = meas.p + self._rng.normal(0.0, self.p.noise_m, 3)
        return RobotState(t_ns=now_ns, pose=meas, wrench=np.zeros(6), ok=True)
