"""시퀀스 재생 (다이어그램의 "시퀀스 재생" + "시퀀스 보간" 블록).

담당하는 것
    1) 시간 정렬   : 새 궤적을 벽시계 시각에 맞춰 시작한다 (= 지나간 스텝 건너뛰기)
    2) 전환 시점   : 약속 구간(commit)이 남아 있으면 그때까지 이전 궤적을 계속 재생
    3) 재생        : play_t 를 재생 배율만큼 진행시키며 1ms 목표를 뽑는다
    4) 블렌딩      : OffsetBlender 로 전환 불연속을 흡수한다

시간축이 두 개다. 헷갈리지 않게 이름을 구분한다.
    now_ns   : 벽시계 (CLOCK_MONOTONIC). 지연 계산, 전환 시점 판단에 쓴다.
    play_t   : 궤적 로컬 시간. 감속 재생 때문에 벽시계보다 느리게 흐를 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..geometry.se3 import Pose
from .blender import OffsetBlender
from .chunk_track import ChunkTrack, TrackSample
from .rate_scaler import RateScaler

NS = 1e-9


@dataclass
class PlayOutput:
    pose: Pose  # 보정 전(블렌딩 포함) 목표 pose
    lin_vel: np.ndarray
    ang_vel: np.ndarray
    eef: int
    rate: float  # 현재 재생 배율
    remaining_s: float  # 남은 재생 시간
    has_track: bool
    switched: bool  # 이번 tick 에 궤적이 교체되었는가


class SequencePlayer:
    def __init__(self, blender: OffsetBlender, rate_scaler: RateScaler) -> None:
        self.blender = blender
        self.rate = rate_scaler
        self.track: Optional[ChunkTrack] = None
        self.pending: Optional[tuple[ChunkTrack, int]] = None  # (track, 전환 예정 시각)
        self.play_t_ns: int = 0
        # 마지막으로 내보낸 명령 (전환 시 C1 연속을 만들기 위한 초기값)
        self.cmd_pose: Optional[Pose] = None
        self.cmd_lin = np.zeros(3)
        self.cmd_ang = np.zeros(3)
        self.cmd_eef = 0
        self.n_switch = 0

    # ------------------------------------------------------------------
    def hold_pose(self, pose: Pose, eef: int = 0) -> None:
        """재생할 궤적이 없을 때의 기준 pose 를 세운다 (기동 시 / HOLD 진입 시)."""
        self.cmd_pose = pose.copy()
        self.cmd_lin = np.zeros(3)
        self.cmd_ang = np.zeros(3)
        self.cmd_eef = eef

    def sync_cmd(self, pose: Pose, lin_vel: np.ndarray, ang_vel: np.ndarray) -> None:
        """하류 단계(필터/Admittance/리미터)를 거친 **최종 명령**을 되먹인다.

        다음 전환에서 C1 연속을 만들려면 기준이 '실제로 내보낸 명령'이어야 한다.
        """
        self.cmd_pose = pose.copy()
        self.cmd_lin = np.asarray(lin_vel, dtype=float).copy()
        self.cmd_ang = np.asarray(ang_vel, dtype=float).copy()

    def schedule(self, track: ChunkTrack, now_ns: int, switch_time_ns: Optional[int] = None) -> None:
        """새 궤적을 예약한다.

        switch_time_ns 를 주지 않으면 max(now, track.anchor_time) 에 전환한다.
        anchor 가 미래(commit_end 기준)면 그 시각까지는 이전 궤적을 계속 재생한다.
        """
        t_sw = switch_time_ns if switch_time_ns is not None else max(now_ns, track.anchor_time_ns)
        # 더 새 청크가 오면 아직 전환하지 않은 예약은 덮어쓴다 (최신 우선).
        self.pending = (track, int(t_sw))

    def drop_pending(self) -> None:
        self.pending = None

    # ------------------------------------------------------------------
    def _do_switch(self, track: ChunkTrack, now_ns: int) -> None:
        # 시간 정렬: 궤적의 로컬 시간을 벽시계에 맞춘다 -> 지나간 스텝은 자동으로 건너뛴다
        self.play_t_ns = max(now_ns, track.anchor_time_ns)
        sample = track.sample(self.play_t_ns)
        if self.cmd_pose is not None:
            self.blender.reseed(self.cmd_pose, self.cmd_lin, self.cmd_ang, sample)
        else:
            self.blender.reset()
        self.track = track
        self.n_switch += 1

    def skipped_steps(self, track: ChunkTrack, now_ns: int) -> float:
        """시간 정렬로 건너뛰게 될 스텝 수 (검증/로깅용)."""
        return max(0.0, (now_ns - track.anchor_time_ns) / track.dt_ns)

    # ------------------------------------------------------------------
    def tick(self, now_ns: int, dt_s: float, freeze: bool = False) -> PlayOutput:
        switched = False
        if self.pending is not None and now_ns >= self.pending[1]:
            track, _ = self.pending
            self.pending = None
            self._do_switch(track, now_ns)
            switched = True

        if self.track is None:
            self.rate.update(0.0, dt_s, freeze=True)
            pose = self.cmd_pose.copy() if self.cmd_pose is not None else Pose()
            return PlayOutput(pose, np.zeros(3), np.zeros(3), self.cmd_eef, 0.0, 0.0, False, switched)

        remaining = self.track.remaining_s(self.play_t_ns)
        rate = self.rate.update(remaining, dt_s, freeze=freeze)
        self.play_t_ns += int(round(rate * dt_s / NS))

        sample = self.track.sample(self.play_t_ns)
        self.blender.step(dt_s)
        pose = self.blender.apply(sample.pose)
        lin, ang = self.blender.apply_vel(sample)
        # 재생 배율만큼 실제 속도도 느려진다
        lin = lin * rate
        ang = ang * rate

        self.cmd_pose = pose.copy()
        self.cmd_lin = lin
        self.cmd_ang = ang
        self.cmd_eef = sample.eef

        return PlayOutput(
            pose=pose,
            lin_vel=lin,
            ang_vel=ang,
            eef=sample.eef,
            rate=rate,
            remaining_s=self.track.remaining_s(self.play_t_ns),
            has_track=True,
            switched=switched,
        )

    # ------------------------------------------------------------------
    def predict(self, from_now_ns: int, horizon_ns: int, dt_ns: int) -> tuple[int, np.ndarray]:
        """약속 궤적(commit) 생성용 예측.

        현재 재생 배율이 유지된다고 가정하고 horizon 동안의 목표 pose 를 샘플링한다.
        블렌딩 오프셋은 해석해로 감쇠시켜 반영한다 (그대로 둔다고 가정하면 AI 에게
        알려준 미래 pose 가 실제보다 뒤처져서, AI 가 어긋난 기준으로 계획하게 된다).
        """
        out = []
        if self.track is None:
            base = self.cmd_pose.copy() if self.cmd_pose is not None else Pose()
            n = max(1, horizon_ns // dt_ns + 1)
            for _ in range(n):
                out.append(base.as_array())
            return from_now_ns, np.array(out)

        play = self.play_t_ns
        rate = self.rate.rate
        n = max(1, horizon_ns // dt_ns + 1)
        for k in range(n):
            e_p, e_w = self.blender.predict_offset(k * dt_ns * NS)
            pose = self.blender.apply_offset(self.track.sample(play).pose, e_p, e_w)
            out.append(pose.as_array())
            play += int(round(rate * dt_ns))
        return from_now_ns, np.array(out)
