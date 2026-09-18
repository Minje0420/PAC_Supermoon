"""anchor 결정 (증분 delta 의 출발점을 정한다).

증분 delta 는 "무엇으로부터의 변위인가"가 정해져야 절대 목표가 된다.
그 출발점을 anchor 라고 부르고, 청크의 anchor_mode 가 어느 쪽인지 알려준다.

    OBS_POSE   : AI 가 본 이미지의 촬영 시각 t_obs 시점의 **측정 pose**.
                 제어 계층이 pose 이력에서 직접 조회한다.
                 -> 모델이 pose 를 입력으로 받든 이미지에서 추정하든 상관없다.
    COMMIT_END : 스냅샷에서 약속한 구간의 끝 pose (미래).
                 AI 가 "추론이 끝났을 때 로봇이 있을 위치"를 기준으로 계획한 경우.
                 -> 건너뛸 양이 거의 0 이 된다.

약속(commit) 이행 검사
    COMMIT_END 로 왔는데 그 사이에 약속이 깨졌을 수 있다.
        - DRAINING/HOLDING/FAULT 로 빠졌다 (epoch 변화)
        - Admittance 변위/추적 오차로 약속 궤적에서 많이 벗어났다
    이때 정책에 따라 거부하거나, 현재 명령 pose 를 anchor 로 다시 잡는다(reanchor).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..geometry.se3 import Pose
from ..policy import ChunkPolicy
from ..protocol.messages import ActionChunk, AnchorMode
from ..state.pose_history import PoseHistory
from ..state.snapshot import SnapshotRegistry, commit_pose_at


@dataclass
class AnchorResult:
    ok: bool
    pose: Optional[Pose] = None
    time_ns: int = 0
    reason: str = ""
    commit_broken: bool = False
    reanchored: bool = False


class AnchorResolver:
    def __init__(self, history: PoseHistory, registry: SnapshotRegistry) -> None:
        self.history = history
        self.registry = registry

    def resolve(
        self,
        chunk: ActionChunk,
        now_ns: int,
        policy: ChunkPolicy,
        current_epoch: int,
        cmd_pose: Optional[Pose],
    ) -> AnchorResult:
        # 상대 동작(body_relative / time_align=restart): 궤적의 '모양'만 의미가 있다.
        # 지연된 만큼 앞을 잘라먹으면 동작이 미완성이 되므로, 지금 명령 pose 에서
        # 궤적 전체를 처음부터 실행한다. 이 경우 전환 간극이 애초에 생기지 않는다.
        if policy.restart_from_now:
            if cmd_pose is None:
                return AnchorResult(False, reason="no_cmd_pose")
            return AnchorResult(True, cmd_pose.copy(), now_ns, reason="restart_from_now")

        if chunk.anchor_mode == AnchorMode.COMMIT_END:
            return self._resolve_commit_end(chunk, now_ns, policy, current_epoch, cmd_pose)
        return self._resolve_obs_pose(chunk, now_ns)

    # ------------------------------------------------------------------
    def _resolve_obs_pose(self, chunk: ActionChunk, now_ns: int) -> AnchorResult:
        pose = self.history.sample(chunk.t_obs_ns)
        if pose is None:
            latest = self.history.latest()
            if latest is None:
                return AnchorResult(False, reason="no_pose_history")
            t_latest, p_latest = latest
            if chunk.t_obs_ns > t_latest:
                # 아직 그 시각의 측정이 안 들어왔다 (아주 짧은 지연). 최신값으로 대체.
                return AnchorResult(True, p_latest, chunk.t_obs_ns, reason="history_extrapolated")
            return AnchorResult(False, reason="t_obs_out_of_history")
        return AnchorResult(True, pose, chunk.t_obs_ns)

    # ------------------------------------------------------------------
    def _resolve_commit_end(
        self,
        chunk: ActionChunk,
        now_ns: int,
        policy: ChunkPolicy,
        current_epoch: int,
        cmd_pose: Optional[Pose],
    ) -> AnchorResult:
        rec = self.registry.get(chunk.snap_id)
        if rec is None:
            return self._broken(policy, now_ns, cmd_pose, "unknown_snap_id")

        broken_reason = ""
        if rec.epoch != current_epoch:
            # 스냅샷 발행 이후 감속/정지/폴트가 있었다 -> AI 의 전제가 깨졌다
            broken_reason = "epoch_changed"
        elif cmd_pose is not None:
            expected = commit_pose_at(rec.snapshot, now_ns)
            if expected is not None:
                dev = float(np.linalg.norm(cmd_pose.p - expected.p))
                if dev > policy.gap_reject_m:
                    broken_reason = "commit_deviation"

        if broken_reason:
            return self._broken(policy, now_ns, cmd_pose, broken_reason)

        c = rec.snapshot.commit
        if c.n == 0:
            return self._broken(policy, now_ns, cmd_pose, "empty_commit")
        return AnchorResult(True, Pose.from_array(c.poses[c.n - 1]), c.t_end_ns)

    # ------------------------------------------------------------------
    def _broken(self, policy: ChunkPolicy, now_ns: int, cmd_pose: Optional[Pose], reason: str) -> AnchorResult:
        if policy.on_broken_commit == "reanchor" and cmd_pose is not None:
            # 지금 명령 pose 를 기준으로 다시 잡는다. 시간 정렬도 지금부터.
            return AnchorResult(True, cmd_pose.copy(), now_ns, reason=reason, commit_broken=True, reanchored=True)
        return AnchorResult(False, reason=reason, commit_broken=True)
