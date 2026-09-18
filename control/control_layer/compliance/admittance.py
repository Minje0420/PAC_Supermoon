"""Admittance 보정.

목표 pose 를 외력에 따라 살짝 밀어준다. 표면에 닿는 작업(실리콘 도포)에서
접촉력을 흡수해 과도한 압력이나 튕김을 막는다.

    M * e_ddot + D * e_dot + K * e = F_ext          (축별 대각 행렬)
    cmd = target ⊕ e

SO-101 에는 힘/토크 센서가 없다. F_ext 는 모터 전류/토크에서 추정한 값을 쓰게 되는데
노이즈가 크므로
    - deadband 를 넉넉히 두고
    - D(감쇠)를 크게, K(강성)를 작게 잡아 느리게 반응시키고
    - 오프셋 크기 자체에 상한을 둔다.
힘 추정이 없으면 enabled=False 로 두면 그대로 통과한다 (구조는 유지).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry.se3 import Pose, apply_delta_world


@dataclass
class AdmittanceParams:
    enabled: bool = False
    M: np.ndarray = field(default_factory=lambda: np.array([2.0, 2.0, 2.0, 0.05, 0.05, 0.05]))
    D: np.ndarray = field(default_factory=lambda: np.array([60.0, 60.0, 60.0, 2.0, 2.0, 2.0]))
    K: np.ndarray = field(default_factory=lambda: np.array([300.0, 300.0, 300.0, 10.0, 10.0, 10.0]))
    deadband: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05]))
    max_offset_p: float = 0.01  # [m]
    max_offset_w: float = 0.1  # [rad]


class Admittance:
    def __init__(self, params: AdmittanceParams | None = None) -> None:
        self.p = params or AdmittanceParams()
        self.e = np.zeros(6)
        self.de = np.zeros(6)

    def reset(self) -> None:
        self.e = np.zeros(6)
        self.de = np.zeros(6)

    def step(self, wrench: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """wrench = [fx, fy, fz, tx, ty, tz] (월드 기준). 반환: (dp, domega)"""
        if not self.p.enabled:
            return np.zeros(3), np.zeros(3)
        f = np.asarray(wrench, dtype=float).copy()
        # deadband: 추정 노이즈를 죽인다
        f = np.sign(f) * np.maximum(np.abs(f) - self.p.deadband, 0.0)
        acc = (f - self.p.D * self.de - self.p.K * self.e) / self.p.M
        self.de = self.de + acc * dt
        self.e = self.e + self.de * dt
        # 오프셋 상한
        np_ = float(np.linalg.norm(self.e[:3]))
        if np_ > self.p.max_offset_p:
            self.e[:3] *= self.p.max_offset_p / np_
            self.de[:3] *= 0.5
        nw = float(np.linalg.norm(self.e[3:]))
        if nw > self.p.max_offset_w:
            self.e[3:] *= self.p.max_offset_w / nw
            self.de[3:] *= 0.5
        return self.e[:3].copy(), self.e[3:].copy()

    def apply(self, target: Pose, wrench: np.ndarray, dt: float) -> Pose:
        dp, dw = self.step(wrench, dt)
        if not self.p.enabled:
            return target
        return apply_delta_world(target, dp, dw)
