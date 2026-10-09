"""노이즈 필터링 (적응 제어 및 신호처리).

One Euro Filter 를 쓴다.
    - 느리게 움직일 때: 강하게 걸러 떨림 제거
    - 빠르게 움직일 때: 약하게 걸러 지연 최소화
저역통과 필터 하나로는 이 둘을 동시에 만족할 수 없어서 고정 cutoff 대신 속도 적응형을 쓴다.
파라미터가 2개(min_cutoff, beta)뿐이라 현장에서 튜닝하기 쉽다.

튜닝 순서
    1) beta = 0 으로 두고 min_cutoff 를 낮춰 정지 시 떨림이 사라질 때까지 내린다.
    2) 빠른 움직임에서 지연이 느껴지면 beta 를 올린다.

자세(쿼터니언)는 직접 필터링할 수 없으므로,
직전 출력 대비 회전 벡터를 만들어 그 벡터를 필터링한 뒤 다시 곱한다.
"""

from __future__ import annotations

import numpy as np

from ..geometry.se3 import Pose, exp_so3, log_so3, quat_conj, quat_mul, quat_normalize


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * np.pi * max(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-9))


class OneEuroVector:
    def __init__(self, dim: int, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self.dim = dim
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: np.ndarray | None = None
        self._dx_prev = np.zeros(dim)

    def reset(self, x: np.ndarray | None = None) -> None:
        self._x_prev = None if x is None else np.asarray(x, dtype=float).copy()
        self._dx_prev = np.zeros(self.dim)

    def filter(self, x: np.ndarray, dt: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._x_prev is None:
            self._x_prev = x.copy()
            return x.copy()
        dx = (x - self._x_prev) / max(dt, 1e-9)
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(dx_hat))
        a = _alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class PoseOneEuro:
    # 주의: 이 필터는 1 kHz 명령 경로에 놓인다. cutoff 를 낮게 잡으면 그만큼 지연이
    # 생기고(1차 LPF 시정수 = 1/(2*pi*fc)), 그 지연이 전환 주기(수십 ms)보다 커지면
    # 추종이 눈에 띄게 나빠진다. 기본값은 지연 20 ms 수준(8 Hz)으로 잡는다.
    # 우리 명령은 이미 스플라인으로 만들어 매끄럽기 때문에, 이 필터의 역할은
    # AI 추정값의 떨림이 청크 전환을 통해 들어오는 것을 눌러주는 정도다.
    def __init__(
        self,
        min_cutoff_pos: float = 8.0,
        beta_pos: float = 0.03,
        min_cutoff_rot: float = 8.0,
        beta_rot: float = 0.03,
    ) -> None:
        self.pos = OneEuroVector(3, min_cutoff_pos, beta_pos)
        self.rot = OneEuroVector(3, min_cutoff_rot, beta_rot)
        self._q_prev: np.ndarray | None = None

    def reset(self, pose: Pose | None = None) -> None:
        self.pos.reset(None if pose is None else pose.p)
        self.rot.reset()
        self._q_prev = None if pose is None else quat_normalize(pose.q).copy()

    def filter(self, pose: Pose, dt: float) -> Pose:
        p = self.pos.filter(pose.p, dt)
        if self._q_prev is None:
            self._q_prev = quat_normalize(pose.q).copy()
            return Pose(p, self._q_prev.copy())
        # 직전 출력 대비 증분 회전을 필터링
        dw = log_so3(quat_mul(pose.q, quat_conj(self._q_prev)))
        dw_hat = self.rot.filter(dw, dt)
        q = quat_normalize(quat_mul(exp_so3(dw_hat), self._q_prev))
        self._q_prev = q
        return Pose(p, q)

    def set_jitter(self, jitter_ms: float, base_cutoff: float = 8.0) -> None:
        """지터가 크면 더 강하게 거른다 (cutoff 를 낮춘다). 하한은 지연을 고려해 둔다."""
        scale = float(np.clip(1.0 - jitter_ms / 100.0, 0.5, 1.0))
        self.pos.min_cutoff = base_cutoff * scale
        self.rot.min_cutoff = base_cutoff * scale
