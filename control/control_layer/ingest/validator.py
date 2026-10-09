"""유효성 / 범위 / 시간 검증 (다이어그램의 검증 다이아몬드).

두 단계로 나눈다.
    stage 1 (check_chunk) : anchor 없이 메시지 자체만으로 판단. 수신 스레드에서 수행.
    stage 2 (check_track) : anchor 를 붙여 절대 궤적을 만든 뒤 판단. RT 루프에서 수행.
                            (작업공간 이탈, 현재 명령과의 간극)

실패하면 이유 문자열을 남긴다. 통계는 그대로 진단 로그가 된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from ..geometry.se3 import Pose, pose_minus
from ..policy import ChunkPolicy
from ..protocol.messages import PROTOCOL_VERSION, ActionChunk
from ..trajectory.chunk_track import ChunkTrack

NS = 1e-9


@dataclass
class Verdict:
    ok: bool
    reason: str = ""

    def __bool__(self) -> bool:  # pragma: no cover - 편의용
        return self.ok


OK = Verdict(True)


@dataclass
class ValidatorStats:
    passed: int = 0
    rejected: Dict[str, int] = field(default_factory=dict)

    def note(self, verdict: Verdict) -> None:
        if verdict.ok:
            self.passed += 1
        else:
            self.rejected[verdict.reason] = self.rejected.get(verdict.reason, 0) + 1


class ChunkValidator:
    def __init__(self, v_max: float = 0.30, w_max: float = 2.0) -> None:
        self.last_seq_id: int = -1
        self.stats = ValidatorStats()
        # 리미터의 속도 한계. 스텝 한계는 반드시 이것과 일관되어야 한다.
        # 스텝 한계가 더 크면 "검증은 통과했는데 리미터가 계속 자르는" 상태가 되고,
        # 명령이 목표를 못 따라가면서 블렌딩 오프셋이 쌓여 진동한다 (wind-up).
        self.v_max = v_max
        self.w_max = w_max
        # 로봇이 맞출 수 있는 자세 자유도 (RobotCapabilities.orientation). apply_capabilities 가 채운다.
        self.orientation = "full"
        # 로봇이 못 맞추는 회전 성분이 스텝당 이보다 작으면 0 으로 버리고, 크면 청크를 거부한다.
        # 학습 모델 출력에는 작은 잡음이 늘 섞이므로 '정확히 0' 을 요구하면 전부 거부된다.
        self.rot_drop_tol = 0.01  # [rad/step]
        self.n_rot_projected = 0

    # ------------------------------------------------------------------
    def project_rotation(self, chunk: ActionChunk) -> Verdict:
        """로봇이 못 맞추는 회전 성분을 청크에서 걷어낸다 (수신 스레드, check_chunk 전에).

        yaw_only      : ωx, ωy 를 버린다 (툴 축은 HAL 이 수직으로 유지)
        position_only : ω 전부를 버린다
        버릴 양이 rot_drop_tol 보다 크면 AI 가 실제로 그 회전을 원한 것이므로 조용히 버리지 않고 거부한다.
        """
        if self.orientation == "full" or chunk.n_steps <= 0 or chunk.steps.shape[1] != 6:
            return OK
        axes = slice(3, 5) if self.orientation == "yaw_only" else slice(3, 6)
        drop = chunk.steps[:, axes]
        if not np.all(np.isfinite(drop)):
            return OK  # NaN 은 check_chunk 가 잡는다
        if float(np.abs(drop).max(initial=0.0)) > self.rot_drop_tol:
            v = Verdict(False, "rot_axis_unsupported")
            self.stats.note(v)
            return v
        if np.any(drop != 0.0):
            chunk.steps[:, axes] = 0.0
            self.n_rot_projected += 1
        return OK

    # ------------------------------------------------------------------
    def check_chunk(self, chunk: ActionChunk, now_ns: int, policy: ChunkPolicy) -> Verdict:
        v = self._check_chunk(chunk, now_ns, policy)
        self.stats.note(v)
        if v.ok:
            self.last_seq_id = chunk.seq_id
        return v

    def _check_chunk(self, chunk: ActionChunk, now_ns: int, policy: ChunkPolicy) -> Verdict:
        if chunk.version != PROTOCOL_VERSION:
            return Verdict(False, "version")
        if chunk.n_steps <= 0:
            return Verdict(False, "empty")
        if chunk.steps.shape[1] != 6 or chunk.eef.shape[0] != chunk.n_steps:
            return Verdict(False, "shape")
        if not np.all(np.isfinite(chunk.steps)):
            return Verdict(False, "nan")
        if chunk.seq_id <= self.last_seq_id:
            return Verdict(False, "stale_seq")  # 순서 뒤바뀜 / 중복

        dt_ms = chunk.dt_ns * 1e-6
        if not (policy.dt_min_ms <= dt_ms <= policy.dt_max_ms):
            return Verdict(False, "dt_range")

        # 스텝당 변화량 (증분이므로 그대로 속도 한계 검사가 된다)
        pos_step = np.linalg.norm(chunk.steps[:, :3], axis=1)
        rot_step = np.linalg.norm(chunk.steps[:, 3:6], axis=1)
        if float(pos_step.max()) > policy.max_step_pos_m:
            return Verdict(False, "step_pos_limit")
        if float(rot_step.max()) > policy.max_step_rot_rad:
            return Verdict(False, "step_rot_limit")
        # 스텝 -> 속도 환산이 리미터 한계를 넘으면 받아봐야 따라갈 수 없다
        dt_s = chunk.dt_ns * NS
        if float(pos_step.max()) / dt_s > self.v_max:
            return Verdict(False, "step_speed_limit")
        if float(rot_step.max()) / dt_s > self.w_max:
            return Verdict(False, "step_ang_speed_limit")
        if not np.all(np.isin(chunk.eef, (0, 1))):
            return Verdict(False, "eef_value")

        # 시간: 너무 오래된 관측이면 쓰지 않는다
        age_ms = (now_ns - chunk.t_obs_ns) * NS * 1e3
        if age_ms > policy.max_age_ms:
            return Verdict(False, "too_old")
        if age_ms < -50.0:  # 미래 시각 -> 시계 동기화 문제
            return Verdict(False, "future_t_obs")
        return OK

    # ------------------------------------------------------------------
    def check_track(
        self,
        track: ChunkTrack,
        now_ns: int,
        policy: ChunkPolicy,
        cmd_pose: Pose | None,
    ) -> Verdict:
        """anchor 를 붙인 뒤의 검증."""
        # 건너뛰고 남는 스텝 수
        skipped = max(0.0, (now_ns - track.anchor_time_ns) / track.dt_ns)
        if track.n - skipped < policy.min_remaining_steps:
            v = Verdict(False, "too_few_remaining")
            self.stats.note(v)
            return v

        lo = np.asarray(policy.workspace_min, dtype=float)
        hi = np.asarray(policy.workspace_max, dtype=float)
        if np.any(track.pos < lo) or np.any(track.pos > hi):
            v = Verdict(False, "workspace")
            self.stats.note(v)
            return v

        if cmd_pose is not None:
            start = track.sample(max(now_ns, track.anchor_time_ns)).pose
            dp, dw = pose_minus(cmd_pose, start)
            gap_p = float(np.linalg.norm(dp))
            gap_w = float(np.linalg.norm(dw))
            if gap_p > policy.gap_reject_m or gap_w > policy.gap_reject_rad:
                v = Verdict(False, "gap_too_large")
                self.stats.note(v)
                return v
            if gap_p > policy.gap_small_m and policy.reanchor == "reject":
                v = Verdict(False, "gap_reject_policy")
                self.stats.note(v)
                return v
        self.stats.note(OK)
        return OK
