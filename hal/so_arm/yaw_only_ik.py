"""yaw_only IK — 툴 축은 수직 아래로 고정하고, 수직축 회전(yaw)만 따라간다.

왜 이게 필요한가
---------------
SO-101 은 팔 관절이 5 개라 6D 자세를 전부 맞출 수 없다.
제어 계층은 이걸 `RobotCapabilities.orientation = "yaw_only"` 로 선언하고,
AI 청크에서 x·y 축 회전 성분을 미리 걷어낸 뒤 목표 pose 를 보낸다.
(control/docs/HAL_INTERFACE.md §3-5)

HAL 은 그 약속을 실제로 지켜야 한다.
    - 툴 축(-z_tcp)을 항상 수직 아래로 유지
    - 목표 쿼터니언에서 yaw 만 뽑아 따라감

민제님 IK(ik_solver_v7)와의 차이
-------------------------------
민제님 IK : 위치 3 + 기울기 2 = 5 식. yaw 는 task 에서 빼고 자유롭게 둔다.
            -> wrist_roll 이 아무 값이나 되어 yaw 를 못 맞춘다.
이 파일   : 위치 3 + 자세 3 = 6 식을 전부 넣고 damped least squares 로 푼다.
            기울기 2 개는 팔 4 축이, yaw 는 wrist_roll 이 맡게 되어 5 개로 풀린다.
            (wrist_roll 은 툴 축을 중심으로 도는 관절이라, 툴이 수직이면 곧 yaw 다)

자세 규약
--------
이 로봇에서 **툴이 수직 아래를 향하는 자세 = 쿼터니언 단위원 (0,0,0,1)** 이다.
거기에 월드 z 축 회전(yaw)만 얹은 것이 목표 자세가 된다.
쿼터니언 순서는 제어 계층과 같은 (x, y, z, w).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from placo_fk import RobotKinematics

# 관절 한계 (ik_solver_v7.py 와 같은 값, URDF 원본)
PHYSICAL_JOINT_LIMITS_RAD = {
    "shoulder_pan": (-1.91986, 1.91986),
    "shoulder_lift": (-1.74533, 1.74533),
    "elbow_flex": (-1.69, 1.69),
    "wrist_flex": (-1.65806, 1.65806),
    "wrist_roll": (-2.74385, 2.84121),
}
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


# ----------------------------------------------------------------------
# 회전 유틸 (scipy 없이 numpy 만)
# ----------------------------------------------------------------------
def rotvec_from_matrix(R: np.ndarray) -> np.ndarray:
    """회전행렬 -> 회전벡터 (axis * angle)."""
    c = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(c))
    if theta < 1e-8:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    if theta > np.pi - 1e-4:  # 180도 근처: 대각 성분으로 축을 구한다
        axis = np.sqrt(np.clip(np.diag(R) * 0.5 + 0.5, 0.0, None))
        k = int(np.argmax(axis))
        sign = np.sign([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]][k]) or 1.0
        return axis / np.linalg.norm(axis) * theta * sign
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / (2.0 * np.sin(theta)) * theta


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def matrix_from_quat(q: np.ndarray) -> np.ndarray:
    """쿼터니언 (x,y,z,w) -> 회전행렬."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """회전행렬 -> 쿼터니언 (x,y,z,w)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                         (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    out = np.zeros(4)
    out[i] = 0.25 * s
    out[j] = (R[j, i] + R[i, j]) / s
    out[k] = (R[k, i] + R[i, k]) / s
    out[3] = (R[k, j] - R[j, k]) / s
    return out


def yaw_from_quat(q: np.ndarray) -> float:
    """목표 쿼터니언에서 수직축 회전(yaw)만 뽑는다.

    툴 좌표계의 x 축을 수평면에 투영한 방향을 yaw 로 본다.
    기울기 성분은 여기서 버려진다 (로봇이 못 맞추므로, 제어 계층도 이를 알고 보낸다).
    """
    x_axis = matrix_from_quat(q)[:, 0]
    return float(np.arctan2(x_axis[1], x_axis[0]))


def tool_down_quat(yaw: float = 0.0) -> np.ndarray:
    """툴이 수직 아래를 향하고 yaw 만큼 돌아간 자세 (x,y,z,w)."""
    return quat_from_matrix(rot_z(yaw))


# ----------------------------------------------------------------------
@dataclass
class IkResult:
    q: np.ndarray            # 관절값 [rad] (실패해도 마지막 값을 담는다)
    ok: bool                 # 목표를 허용 오차 안에서 맞췄는가
    pos_err: float           # [m]
    rot_err: float           # [rad]
    iterations: int
    reason: str = ""         # ok=False 일 때 사유 (HAL 의 note 로 그대로 올린다)


class YawOnlyIK:
    def __init__(
        self,
        urdf_path: str | Path,
        tcp_frame: str = "tcp_link",
        damping: float = 0.05,
        limit_margin_ratio: float = 0.90,   # 물리 한계의 90% 만 사용
        rot_weight: float = 0.5,            # 자세 오차 가중치 (1 rad 과 1 m 를 같은 크기로 보지 않게)
        # 수렴 기준과 성공 판정을 따로 둔다. 수렴 기준이 느슨하면(예전 0.3 mm / 0.3 도) 직전 해에서
        # 시작할 때 오차가 기준을 넘을 때까지 관절을 안 움직이다가 한 번에 보정해, 관절 명령이
        # 0.3 도짜리 계단이 된다 (순간 관절 속도가 실제의 몇 배로 튄다).
        pos_tol: float = 1e-5,              # 수렴 기준 0.01 mm
        rot_tol: float = 1e-4,              # 수렴 기준 0.006 도
        ok_pos_tol: float = 9e-4,           # 성공 판정 0.9 mm
        ok_rot_tol: float = 1.5e-2,         # 성공 판정 0.86 도
        max_step_rad: float = 0.15,
    ) -> None:
        self.joint_names = list(JOINT_NAMES)
        self.n = len(self.joint_names)
        self.damping = damping
        self.rot_weight = rot_weight
        self.pos_tol = pos_tol
        self.rot_tol = rot_tol
        self.ok_pos_tol = ok_pos_tol
        self.ok_rot_tol = ok_rot_tol
        self.max_step_rad = max_step_rad

        self.safe_limits = {}
        for name, (lo, hi) in PHYSICAL_JOINT_LIMITS_RAD.items():
            c, h = (lo + hi) * 0.5, (hi - lo) * 0.5 * limit_margin_ratio
            self.safe_limits[name] = (c - h, c + h)
        self._lo = np.array([self.safe_limits[n][0] for n in self.joint_names])
        self._hi = np.array([self.safe_limits[n][1] for n in self.joint_names])

        self._fk = RobotKinematics(urdf_path=str(urdf_path), target_frame_name=tcp_frame,
                                   joint_names=self.joint_names)

    # ------------------------------------------------------------------
    def fk(self, q_rad: np.ndarray) -> np.ndarray:
        """관절값 -> TCP 의 4x4 변환행렬 (로봇 base 기준).

        placo 래퍼가 '도' 를 받으므로 여기서 변환한다 (민제님이 찾은 부분).
        """
        return self._fk.forward_kinematics(np.rad2deg(np.asarray(q_rad, dtype=float)))

    def tool_direction(self, q_rad: np.ndarray) -> np.ndarray:
        """툴이 향하는 단위벡터. 수직 아래면 (0,0,-1)."""
        return -self.fk(q_rad)[:3, 2]

    def clamp(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), self._lo, self._hi)

    def at_limit(self, q: np.ndarray, eps: float = 1e-3) -> list[str]:
        """한계에 붙어 있는 관절 이름들 (실패 원인 설명용)."""
        return [n for i, n in enumerate(self.joint_names)
                if q[i] <= self._lo[i] + eps or q[i] >= self._hi[i] - eps]

    # ------------------------------------------------------------------
    def _jacobian(self, q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """수치 야코비안 6x5 (위치 3 + 회전 3). FK 를 n+1 번 부른다."""
        J = np.zeros((6, self.n))
        T0 = self.fk(q)
        p0, R0 = T0[:3, 3], T0[:3, :3]
        for i in range(self.n):
            qp = q.copy()
            qp[i] += eps
            Tp = self.fk(qp)
            J[:3, i] = (Tp[:3, 3] - p0) / eps
            J[3:, i] = rotvec_from_matrix(Tp[:3, :3] @ R0.T) / eps
        return J

    # ------------------------------------------------------------------
    def solve(self, p_target: np.ndarray, yaw: float, q_init: np.ndarray,
              max_iter: int = 60) -> IkResult:
        """위치 + yaw 를 만족하는 관절값을 찾는다.

        q_init 은 **직전 해**를 넣는다. 0 에서 시작하면 엉뚱한 해로 빠질 수 있다.
        """
        q = self.clamp(np.asarray(q_init, dtype=float).copy())
        p_target = np.asarray(p_target, dtype=float).reshape(3)
        R_goal = rot_z(float(yaw))          # 툴 수직 아래 + yaw
        w = self.rot_weight
        it = 0

        for it in range(1, max_iter + 1):
            T = self.fk(q)
            e_pos = p_target - T[:3, 3]
            e_rot = rotvec_from_matrix(R_goal @ T[:3, :3].T)
            if np.linalg.norm(e_pos) < self.pos_tol and np.linalg.norm(e_rot) < self.rot_tol:
                break

            J = self._jacobian(q)
            J[3:] *= w
            e = np.concatenate([e_pos, e_rot * w])
            lam = self.damping + 0.05 * float(np.linalg.norm(e_pos))
            dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), e)
            n = float(np.linalg.norm(dq))
            if n > self.max_step_rad:
                dq *= self.max_step_rad / n
            q = self.clamp(q + dq)

        T = self.fk(q)
        pos_err = float(np.linalg.norm(p_target - T[:3, 3]))
        rot_err = float(np.linalg.norm(rotvec_from_matrix(R_goal @ T[:3, :3].T)))
        ok = pos_err < self.ok_pos_tol and rot_err < self.ok_rot_tol

        reason = ""
        if not ok:
            stuck = self.at_limit(q)
            if "wrist_roll" in stuck:
                reason = "yaw_out_of_range"          # yaw 를 만들 관절이 한계에 걸렸다
            elif stuck:
                reason = "joint_limit:" + ",".join(stuck)
            else:
                reason = "unreachable"              # 팔이 닿지 않는 곳
        return IkResult(q=q, ok=ok, pos_err=pos_err, rot_err=rot_err, iterations=it, reason=reason)

    # ------------------------------------------------------------------
    def solve_pose(self, p_target: np.ndarray, quat_xyzw: np.ndarray,
                   q_init: np.ndarray, max_iter: int = 60) -> IkResult:
        """제어 계층이 보내는 목표 pose 를 그대로 받는 형태.

        쿼터니언에서 yaw 만 뽑아 쓴다 (yaw_only 규약).
        """
        return self.solve(p_target, yaw_from_quat(quat_xyzw), q_init, max_iter)
