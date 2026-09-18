"""청크 전환 보간 (오프셋 동역학).

풀려는 문제
-----------
새 청크의 절대 목표 궤적 T(t) 는 'AI 가 본 시점의 pose(anchor)' 를 기준으로 만들어진다.
그런데 전환 순간 로봇이 실제로 있는 곳은 거기가 아니다.
    - 추론하는 동안 이전 청크를 따라 계속 움직였고
    - 추적 오차, Admittance 변위, 감속/정지가 끼어들 수 있다.

예시 (사용자 시나리오)
    이전 명령: x 로 +5 이동   ->  x=3 일 때 촬영(t_obs), 추론 시작
    추론 중에도 계속 움직여   ->  청크 도착 시 x=4, 속도는 여전히 +x 방향
    새 명령: (x=3 기준으로) y 로 +3   ->  절대 목표는 (3, 3)

    목표를 그냥 (3,3) 으로 갈아끼우면 명령이 x 방향으로 -1 만큼 순간 점프한다.
    실제 로봇은 +x 로 달리고 있으므로 속도도 불연속이 된다. 모터가 충격을 받는다.

해결: 목표를 바꾸는 게 아니라 '오프셋'을 따로 두고 그 오프셋을 0 으로 수렴시킨다.
-----------------------------------------------------------------------------
    cmd(t) = T(t) ⊕ e(t)

    e(t) 는 임계감쇠 2차 시스템으로 0 에 수렴시킨다:
        ë = -2ω·ė - ω²·e          (ζ = 1, ω = 1/tau)

    초기값을 이렇게 잡는 것이 핵심이다:
        e(0)  = cmd_prev  ⊖ T(0)       <- 위치 불연속 제거
        ė(0)  = v_cmd_prev - v_T(0)    <- 속도 불연속 제거

    그러면
      * 전환 순간 cmd 는 직전 명령과 위치/속도가 모두 이어진다 (C1 연속).
      * 시간이 지나면 e -> 0 이므로 결국 AI 가 의도한 절대 목표 (3,3) 위에 올라선다.
      * 위 예시에서 x 는 4 -> 부드럽게 감속 -> 방향을 바꿔 3 으로 수렴한다.
        y 는 새 궤적을 조금 늦게 따라붙는다.

    임계감쇠라 오버슈트가 거의 없고, 해석해는
        e(t) = (e0 + (ė0 + ω·e0)·t) · exp(-ω·t)
    정착 시간(1% 기준)은 약 4.6·tau 다.

정책 (config/chunk_policy.json 의 reanchor)
    offset_decay : 위 동작. 대상이 월드에 고정된 작업(용접선 추종, 도포)에 쓴다.
    shift        : 오프셋을 줄이지 않고 유지한다. 궤적 '모양'만 의미가 있는
                   상대 동작(밀기, 흔들기)에 쓴다. 위 예시의 결과는 (4, 3) 이 된다.
    hard         : 오프셋 없이 즉시 전환 (비교/디버깅용. 실기에서는 쓰지 말 것)

회전도 똑같이 처리한다. 다만 오프셋은 월드 기준 회전 벡터이고 적용은 왼쪽 곱이다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.se3 import Pose, apply_delta_world, pose_minus
from .chunk_track import TrackSample


def _clamp_norm(v: np.ndarray, limit: float) -> np.ndarray:
    if limit <= 0.0:
        return v
    n = float(np.linalg.norm(v))
    if n > limit:
        return v * (limit / n)
    return v


@dataclass
class BlendState:
    e_p: np.ndarray  # 위치 오프셋 [m]
    de_p: np.ndarray  # 위치 오프셋 속도 [m/s]
    e_w: np.ndarray  # 회전 오프셋 (회전 벡터) [rad]
    de_w: np.ndarray  # 회전 오프셋 속도 [rad/s]


class OffsetBlender:
    def __init__(
        self,
        tau_s: float = 0.15,
        mode: str = "offset_decay",
        max_corr_speed: float = 0.25,  # 오프셋 보정이 더할 수 있는 최대 속도 [m/s]
        max_corr_ang_speed: float = 1.5,  # [rad/s]
    ) -> None:
        self.tau_s = float(tau_s)
        self.mode = mode
        self.max_corr_speed = float(max_corr_speed)
        self.max_corr_ang_speed = float(max_corr_ang_speed)
        self.state = BlendState(np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.state = BlendState(np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))

    def reseed(
        self,
        cmd_pose: Pose,
        cmd_lin_vel: np.ndarray,
        cmd_ang_vel: np.ndarray,
        target: TrackSample,
    ) -> None:
        """새 궤적으로 전환할 때 호출. 현재 명령 상태와 새 궤적의 차이를 오프셋으로 흡수한다."""
        if self.mode == "hard":
            self.reset()
            return
        e_p, e_w = pose_minus(cmd_pose, target.pose)
        self.state.e_p = e_p
        self.state.e_w = e_w
        if self.mode == "shift":
            # 오프셋을 그대로 유지 (속도항 불필요)
            self.state.de_p = np.zeros(3)
            self.state.de_w = np.zeros(3)
        else:
            self.state.de_p = np.asarray(cmd_lin_vel, dtype=float) - target.lin_vel
            self.state.de_w = np.asarray(cmd_ang_vel, dtype=float) - target.ang_vel

    def gap_norm(self, cmd_pose: Pose, target_pose: Pose) -> tuple[float, float]:
        """(위치 간극 [m], 자세 간극 [rad]) — 청크 채택 여부 판정에 쓴다."""
        e_p, e_w = pose_minus(cmd_pose, target_pose)
        return float(np.linalg.norm(e_p)), float(np.linalg.norm(e_w))

    # ------------------------------------------------------------------
    def step(self, dt_s: float) -> None:
        """1kHz 루프마다 호출. 오프셋을 0 으로 수렴시킨다."""
        if self.mode in ("shift", "hard"):
            return
        w = 1.0 / max(self.tau_s, 1e-4)
        s = self.state
        # 임계감쇠 2차 시스템, semi-implicit Euler
        acc_p = -2.0 * w * s.de_p - (w * w) * s.e_p
        acc_w = -2.0 * w * s.de_w - (w * w) * s.e_w
        s.de_p = _clamp_norm(s.de_p + acc_p * dt_s, self.max_corr_speed)
        s.de_w = _clamp_norm(s.de_w + acc_w * dt_s, self.max_corr_ang_speed)
        s.e_p = s.e_p + s.de_p * dt_s
        s.e_w = s.e_w + s.de_w * dt_s

    def predict_offset(self, dt_ahead: float) -> tuple[np.ndarray, np.ndarray]:
        """dt_ahead 초 뒤의 오프셋 (해석해).

        약속 궤적(commit)을 만들 때 쓴다. 오프셋이 '지금 값 그대로'라고 가정하면
        AI 에게 알려준 미래 pose 가 실제보다 뒤처져서, AI 가 매번 어긋난 곳을
        기준으로 계획하게 된다. 임계감쇠 해:
            e(t) = (e0 + (de0 + w*e0) t) * exp(-w t)
        """
        if self.mode in ("shift", "hard"):
            return self.state.e_p.copy(), self.state.e_w.copy()
        w = 1.0 / max(self.tau_s, 1e-4)
        t = max(0.0, float(dt_ahead))
        decay = np.exp(-w * t)
        e_p = (self.state.e_p + (self.state.de_p + w * self.state.e_p) * t) * decay
        e_w = (self.state.e_w + (self.state.de_w + w * self.state.e_w) * t) * decay
        return e_p, e_w

    def apply_offset(self, target_pose: Pose, e_p: np.ndarray, e_w: np.ndarray) -> Pose:
        return apply_delta_world(target_pose, e_p, e_w)

    def apply(self, target_pose: Pose) -> Pose:
        return apply_delta_world(target_pose, self.state.e_p, self.state.e_w)

    def apply_vel(self, target: TrackSample) -> tuple[np.ndarray, np.ndarray]:
        """오프셋까지 반영한 명령 속도 (다음 전환의 ė(0) 로 쓰인다)."""
        return target.lin_vel + self.state.de_p, target.ang_vel + self.state.de_w

    @property
    def offset_norm(self) -> tuple[float, float]:
        return float(np.linalg.norm(self.state.e_p)), float(np.linalg.norm(self.state.e_w))

    @property
    def settled(self) -> bool:
        return self.offset_norm[0] < 1e-5 and self.offset_norm[1] < 1e-4
