"""속도/가속도 리미터 (마지막 안전망).

앞 단계가 아무리 부드러운 명령을 만들어도, 버그나 예외 경로(Failback 전환 등)에서
명령이 튈 수 있다. HAL 로 내보내기 직전에 물리적 한계로 한 번 더 자른다.

방향을 보존하기 위해 축별이 아니라 **노름 기준**으로 스케일한다.
(축별로 자르면 경로가 휜다.)

    v_des = (p_target - p_prev) / dt      -> |v| <= v_max 로 스케일
    dv    = v_des - v_prev                -> |dv| <= a_max * dt 로 스케일
    p     = p_prev + v * dt
"""

from __future__ import annotations

import numpy as np

from ..geometry.se3 import Pose, exp_so3, log_so3, quat_conj, quat_mul, quat_normalize


def _clamp_norm(v: np.ndarray, limit: float) -> tuple[np.ndarray, bool]:
    n = float(np.linalg.norm(v))
    if limit > 0.0 and n > limit:
        return v * (limit / n), True
    return v, False


class PoseRateLimiter:
    def __init__(
        self,
        v_max: float = 0.30,  # m/s
        a_max: float = 3.0,  # m/s^2
        w_max: float = 2.0,  # rad/s
        alpha_max: float = 20.0,  # rad/s^2
    ) -> None:
        self.v_max, self.a_max = v_max, a_max
        self.w_max, self.alpha_max = w_max, alpha_max
        self._p_prev: np.ndarray | None = None
        self._q_prev: np.ndarray | None = None
        self._v_prev = np.zeros(3)
        self._w_prev = np.zeros(3)
        self.n_clamped = 0

    def reset(self, pose: Pose) -> None:
        self._p_prev = pose.p.copy()
        self._q_prev = quat_normalize(pose.q).copy()
        self._v_prev = np.zeros(3)
        self._w_prev = np.zeros(3)

    def apply(self, target: Pose, dt: float) -> Pose:
        if self._p_prev is None or self._q_prev is None:
            self.reset(target)
            return target.copy()

        clamped = False
        v_des = (target.p - self._p_prev) / max(dt, 1e-9)
        v_des, c1 = _clamp_norm(v_des, self.v_max)
        dv, c2 = _clamp_norm(v_des - self._v_prev, self.a_max * dt)
        v = self._v_prev + dv
        p = self._p_prev + v * dt

        w_des = log_so3(quat_mul(target.q, quat_conj(self._q_prev))) / max(dt, 1e-9)
        w_des, c3 = _clamp_norm(w_des, self.w_max)
        dw, c4 = _clamp_norm(w_des - self._w_prev, self.alpha_max * dt)
        w = self._w_prev + dw
        q = quat_normalize(quat_mul(exp_so3(w * dt), self._q_prev))

        clamped = c1 or c2 or c3 or c4
        if clamped:
            self.n_clamped += 1

        self._p_prev, self._q_prev = p, q
        self._v_prev, self._w_prev = v, w
        return Pose(p, q)

    @property
    def velocity(self) -> tuple[np.ndarray, np.ndarray]:
        return self._v_prev.copy(), self._w_prev.copy()
