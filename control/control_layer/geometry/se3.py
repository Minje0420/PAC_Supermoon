"""SE(3) / SO(3) 기본 연산.

규약
----
- 쿼터니언은 (x, y, z, w) 순서, float64.
- 회전 delta 는 '회전 벡터' (axis-angle, rad). omega = theta * axis_unit.
- 회전 delta 의 적용은 **월드 좌표계 기준 왼쪽 곱**:
      R_k = Exp(omega_k) @ R_{k-1}
  (툴 좌표계 기준이면 오른쪽 곱이 되므로 결과가 다르다. 반드시 왼쪽 곱으로 통일.)
- 회전 벡터끼리 더하면 안 된다. 반드시 quat_mul 로 합성한다.

scipy 의존성을 피하기 위해 numpy 만으로 구현한다 (C++ 포팅도 그대로 가능).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12
SMALL_ANGLE = 1e-8


# --------------------------------------------------------------------------
# quaternion
# --------------------------------------------------------------------------
def quat_identity() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 1.0])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < EPS:
        return quat_identity()
    return np.asarray(q, dtype=float) / n


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a * b (회전 합성: b 를 먼저, a 를 나중에 적용)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """벡터 v 를 쿼터니언 q 로 회전."""
    qv = np.array([v[0], v[1], v[2], 0.0])
    return quat_mul(quat_mul(q, qv), quat_conj(q))[:3]


def exp_so3(omega: np.ndarray) -> np.ndarray:
    """회전 벡터 -> 쿼터니언 (Rodrigues)."""
    omega = np.asarray(omega, dtype=float)
    theta = float(np.linalg.norm(omega))
    if theta < SMALL_ANGLE:
        # 1차 근사: q ~ (omega/2, 1)
        return quat_normalize(np.array([omega[0] * 0.5, omega[1] * 0.5, omega[2] * 0.5, 1.0]))
    axis = omega / theta
    s = np.sin(theta * 0.5)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(theta * 0.5)])


def log_so3(q: np.ndarray) -> np.ndarray:
    """쿼터니언 -> 회전 벡터. 항상 |theta| <= pi 인 최단 회전을 돌려준다."""
    q = quat_normalize(q)
    if q[3] < 0.0:  # 최단 경로 선택 (q 와 -q 는 같은 회전)
        q = -q
    v = q[:3]
    nv = float(np.linalg.norm(v))
    if nv < SMALL_ANGLE:
        return 2.0 * v
    theta = 2.0 * np.arctan2(nv, q[3])
    return v / nv * theta


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """구면 선형 보간. 자세 보간은 반드시 이걸 쓴다 (rpy 선형보간 금지)."""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:  # 거의 같은 자세 -> 선형보간 후 정규화
        return quat_normalize(q0 + t * (q1 - q0))
    theta0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin0 = np.sin(theta0)
    s0 = np.sin((1.0 - t) * theta0) / sin0
    s1 = np.sin(t * theta0) / sin0
    return quat_normalize(s0 * q0 + s1 * q1)


# --------------------------------------------------------------------------
# pose
# --------------------------------------------------------------------------
@dataclass
class Pose:
    """월드 좌표계 EEF pose."""

    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q: np.ndarray = field(default_factory=quat_identity)

    def copy(self) -> "Pose":
        return Pose(self.p.copy(), self.q.copy())

    def is_finite(self) -> bool:
        return bool(np.all(np.isfinite(self.p)) and np.all(np.isfinite(self.q)))

    def as_array(self) -> np.ndarray:
        """(7,) = [px, py, pz, qx, qy, qz, qw]"""
        return np.concatenate([self.p, self.q])

    @staticmethod
    def from_array(a: np.ndarray) -> "Pose":
        return Pose(np.asarray(a[:3], dtype=float).copy(), quat_normalize(np.asarray(a[3:7], dtype=float)))


def apply_delta_world(pose: Pose, dp: np.ndarray, domega: np.ndarray) -> Pose:
    """월드 좌표계 기준 delta 적용.  p' = p + dp,  R' = Exp(domega) @ R"""
    return Pose(pose.p + np.asarray(dp, dtype=float), quat_normalize(quat_mul(exp_so3(domega), pose.q)))


def pose_minus(a: Pose, b: Pose) -> tuple[np.ndarray, np.ndarray]:
    """a ⊖ b : b 에서 a 로 가는 월드 기준 delta (dp, domega).

    apply_delta_world(b, *pose_minus(a, b)) == a
    """
    dp = a.p - b.p
    domega = log_so3(quat_mul(a.q, quat_conj(b.q)))
    return dp, domega


def pose_interp(a: Pose, b: Pose, t: float) -> Pose:
    return Pose(a.p + (b.p - a.p) * t, slerp(a.q, b.q, t))
