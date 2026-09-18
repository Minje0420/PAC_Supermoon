"""제어 계층 상태기계.

    TRACKING  정상 재생
    DRAINING  남은 청크가 곧 소진됨 -> 시간축을 늘려 감속 (RateScaler 가 실제 감속 담당)
    HOLDING   정지. 마지막 '명령' pose 유지. EEF 는 safe 값(펌프 OFF)으로 강제.
    FAULT     HOLD 가 너무 오래 지속 -> 상위에 알리고 수동 재개를 기다린다

epoch
-----
DRAINING / HOLDING / FAULT 로 들어갈 때마다 epoch 을 올린다.
AI 계층에 보낸 '약속 궤적(commit)'은 그 epoch 에서만 유효하다.
로봇이 멈춰버렸는데 AI 는 계속 움직인다고 가정하고 만든 청크를 받으면 안 되기 때문이다.
청크의 snap_id 가 가리키는 스냅샷의 epoch 과 현재 epoch 이 다르면 '약속이 깨진' 것으로 본다.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..protocol.messages import ControlMode

NS = 1e-9


@dataclass
class ModeParams:
    t_low_s: float = 0.15  # 남은 재생 시간이 이보다 적으면 DRAINING
    t_hold_timeout_s: float = 2.0  # HOLDING 이 이보다 길어지면 FAULT
    resume_rate: float = 0.05  # 재생 배율이 이 값을 넘으면 TRACKING 복귀로 본다
    t_exhausted_s: float = 0.005  # 남은 재생 시간이 이보다 적으면 소진으로 본다


class ModeMachine:
    def __init__(self, params: ModeParams | None = None) -> None:
        self.p = params or ModeParams()
        self.mode = ControlMode.IDLE
        self.epoch = 0
        self.t_mode_enter_ns = 0
        self._prev_mode = ControlMode.IDLE

    def _enter(self, mode: ControlMode, now_ns: int) -> None:
        if mode == self.mode:
            return
        self._prev_mode = self.mode
        self.mode = mode
        self.t_mode_enter_ns = now_ns
        if mode in (ControlMode.DRAINING, ControlMode.HOLDING, ControlMode.FAULT):
            self.epoch += 1

    def force_fault(self, now_ns: int) -> None:
        self._enter(ControlMode.FAULT, now_ns)

    def clear_fault(self, now_ns: int) -> None:
        if self.mode == ControlMode.FAULT:
            self._enter(ControlMode.IDLE, now_ns)

    def update(self, now_ns: int, has_track: bool, remaining_s: float, rate: float) -> ControlMode:
        if self.mode == ControlMode.FAULT:
            return self.mode  # 수동 해제 전까지 유지

        if not has_track:
            if self.mode in (ControlMode.IDLE, ControlMode.HOLDING):
                self._check_hold_timeout(now_ns)
                return self.mode
            self._enter(ControlMode.HOLDING, now_ns)
            return self.mode

        if remaining_s <= self.p.t_exhausted_s and rate <= self.p.resume_rate:
            self._enter(ControlMode.HOLDING, now_ns)
            self._check_hold_timeout(now_ns)
        elif remaining_s < self.p.t_low_s:
            self._enter(ControlMode.DRAINING, now_ns)
        else:
            self._enter(ControlMode.TRACKING, now_ns)
        return self.mode

    def _check_hold_timeout(self, now_ns: int) -> None:
        if self.mode != ControlMode.HOLDING:
            return
        if (now_ns - self.t_mode_enter_ns) * NS > self.p.t_hold_timeout_s:
            self._enter(ControlMode.FAULT, now_ns)

    @property
    def is_moving(self) -> bool:
        return self.mode in (ControlMode.TRACKING, ControlMode.DRAINING)

    @property
    def frozen(self) -> bool:
        """재생을 멈춰야 하는 상태."""
        return self.mode in (ControlMode.HOLDING, ControlMode.FAULT)
