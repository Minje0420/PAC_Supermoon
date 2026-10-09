"""스냅샷 발행 + 등록부 (제어 계층 -> AI 추론 계층 피드백).

왜 필요한가
-----------
AI 가 추론하는 동안에도 로봇은 움직인다. 그래서 AI 에게
    "지금 pose 는 이렇고, 앞으로 commit_end 까지는 이 궤적대로 갈 것이다"
를 미리 알려준다. AI(또는 어댑터)는 이걸 기준으로 계획하므로
제어 계층이 나중에 건너뛸 양이 거의 없어진다.

모델 능력별 사용법 (모델 자체는 고치지 않는다)
    L0 영상 전용 모델   : 스냅샷을 무시해도 됨. 대신 t_obs 를 정확히 실어보내면
                          제어 계층이 pose 이력에서 anchor 를 찾는다. (AnchorMode.OBS_POSE)
    L1 state 입력 모델  : 어댑터가 measured 대신 **commit 끝 pose** 를 state 로 넣는다.
                          -> AnchorMode.COMMIT_END. 건너뛰기가 거의 사라진다.
    L2 prefix 조건화    : commit 궤적 전체를 조건으로 넣는다 (RTC 계열).

등록부(registry)는 발행한 스냅샷을 snap_id 로 보관한다.
청크가 되돌려준 snap_id 로 "무엇을 전제로 만들어졌는지"를 조회한다.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..geometry.se3 import Pose
from ..protocol.messages import CommitTrajectory, ControlMode, StateSnapshot
from ..trajectory.player import SequencePlayer
from .latency_monitor import LatencyMonitor


@dataclass
class SnapshotRecord:
    snapshot: StateSnapshot
    epoch: int  # 발행 당시 ModeMachine.epoch


class SnapshotRegistry:
    def __init__(self, capacity: int = 64) -> None:
        self._items: "OrderedDict[int, SnapshotRecord]" = OrderedDict()
        self.capacity = capacity

    def add(self, snapshot: StateSnapshot, epoch: int) -> None:
        self._items[snapshot.snap_id] = SnapshotRecord(snapshot, epoch)
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def get(self, snap_id: int) -> Optional[SnapshotRecord]:
        return self._items.get(snap_id)

    def latest(self) -> Optional[SnapshotRecord]:
        if not self._items:
            return None
        return next(reversed(self._items.values()))


class SnapshotPublisher:
    """일정 주기(보통 카메라 프레임 레이트)로 스냅샷을 만들어 발행한다."""

    def __init__(
        self,
        player: SequencePlayer,
        latency: LatencyMonitor,
        registry: SnapshotRegistry,
        period_ns: int = 33_333_333,
        commit_dt_ns: int = 10_000_000,
        min_commit_ms: float = 30.0,
        max_commit_ms: float = 500.0,
    ) -> None:
        self.player = player
        self.latency = latency
        self.registry = registry
        self.period_ns = period_ns
        self.commit_dt_ns = commit_dt_ns
        self.min_commit_ms = min_commit_ms
        self.max_commit_ms = max_commit_ms
        self._next_ns = 0
        self._seq = 0

    def due(self, now_ns: int) -> bool:
        return now_ns >= self._next_ns

    def build(self, now_ns: int, measured: Pose, mode: ControlMode, epoch: int) -> StateSnapshot:
        self._seq += 1
        horizon = self.latency.commit_horizon_ns(min_ms=self.min_commit_ms, max_ms=self.max_commit_ms)
        t_start, poses = self.player.predict(now_ns, horizon, self.commit_dt_ns)
        from ..protocol.messages import MAX_COMMIT

        if poses.shape[0] > MAX_COMMIT:
            poses = poses[:MAX_COMMIT]
        snap = StateSnapshot(
            snap_id=self._seq,
            t_meas_ns=now_ns,
            measured=measured.as_array(),
            commit=CommitTrajectory(t_start_ns=t_start, dt_ns=self.commit_dt_ns, poses=np.asarray(poses)),
            t_infer_hat_ns=int(self.latency.p95_ns),
            jitter_ns=int(self.latency.jitter_ns),
            mode=mode,
        )
        self._next_ns = now_ns + self.period_ns
        self.registry.add(snap, epoch)
        return snap


def commit_pose_at(snap: StateSnapshot, t_ns: int) -> Optional[Pose]:
    """스냅샷의 약속 궤적에서 t_ns 시점의 예정 pose 를 뽑는다 (선형/slerp 보간)."""
    c = snap.commit
    if c.n == 0:
        return None
    from ..geometry.se3 import pose_interp

    u = (t_ns - c.t_start_ns) / c.dt_ns
    if u <= 0:
        return Pose.from_array(c.poses[0])
    if u >= c.n - 1:
        return Pose.from_array(c.poses[c.n - 1])
    k = int(np.floor(u))
    f = u - k
    return pose_interp(Pose.from_array(c.poses[k]), Pose.from_array(c.poses[k + 1]), float(f))
