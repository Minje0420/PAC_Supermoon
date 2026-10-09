"""가짜 AI 추론 계층 (제어 계층 단독 검증용).

진짜 모델 없이도 제어 계층을 시험할 수 있게, AI 계층이 하는 일만 흉내낸다.
    - 스냅샷 수신
    - 추론 지연 (평균 + 지터 + 가끔 누락)
    - 정해진 경로(직선/사인)를 따라가는 EEF delta 시퀀스 생성 (증분)
    - snap_id / t_obs / anchor_mode 를 실어 송신

anchor_mode 로 L0 / L1 동작을 모두 시험할 수 있다.
    OBS_POSE   : 관측 시점 pose 기준 (건너뛰기 + 블렌딩 경로를 시험)
    COMMIT_END : 약속 끝 pose 기준 (건너뛰기가 거의 사라지는지 확인)

사용 예
    python -m tools.fake_ai_node --endpoint ipc:///tmp/pac_action --snapshots ipc:///tmp/pac_snapshot
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from control_layer.geometry.se3 import Pose, log_so3
from control_layer.protocol.chunk_codec import encode_chunk
from control_layer.protocol.messages import ActionChunk, AnchorMode
from control_layer.protocol.snapshot_codec import decode_snapshot
from control_layer.state.snapshot import commit_pose_at

NS = 1e-9


class LinePlanner:
    """월드 좌표계에서 직선 용접선을 따라가는 계획기.

    실제 모델 자리에 들어갈 부분. 출력은 항상 '증분 EEF delta' 다.
    """

    def __init__(self, start: np.ndarray, direction: np.ndarray, speed: float = 0.02, z: float = 0.0,
                 gain: float = 0.25, max_step_m: float = 0.006,
                 amp: float = 0.0, wavelength: float = 0.2, align_yaw: bool = False,
                 yaw_gain: float = 0.3, max_step_rad: float = 0.05):
        self.start = np.asarray(start, dtype=float)
        self.dir = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
        self.speed = speed
        self.z = z
        # 용접선을 사인 곡선으로 두면 자세(yaw) 정렬 동작까지 볼 수 있다.
        # amp=0 이면 직선.
        self.amp = amp
        self.wavelength = wavelength
        self.align_yaw = align_yaw
        self.yaw_gain = yaw_gain
        self.max_step_rad = max_step_rad
        # 한 스텝에 얼마나 공격적으로 수렴시킬지. 제어 계층의 스텝 한계를 넘으면
        # 청크가 통째로 거부되므로, 계획기 쪽에서 먼저 잘라준다.
        self.gain = gain
        self.max_step_m = max_step_m

    def seam_point(self, s: float) -> np.ndarray:
        """선 위 진행거리 s 에서의 용접선 위치."""
        lateral = np.array([-self.dir[1], self.dir[0], 0.0])  # 진행방향에 수직
        offset = self.amp * np.sin(2 * np.pi * s / self.wavelength) if self.amp else 0.0
        p = self.start + self.dir * s + lateral * offset
        p[2] = self.z
        return p

    def seam_yaw(self, s: float) -> float:
        """용접선 접선 방향 (툴을 여기에 맞춘다)."""
        if not self.amp:
            return float(np.arctan2(self.dir[1], self.dir[0]))
        slope = self.amp * (2 * np.pi / self.wavelength) * np.cos(2 * np.pi * s / self.wavelength)
        base = np.arctan2(self.dir[1], self.dir[0])
        return float(base + np.arctan(slope))

    def plan(self, anchor: Pose, n_steps: int, dt_s: float, t_elapsed: float) -> np.ndarray:
        """anchor 에서 출발해 용접선 위로 붙은 뒤 선을 따라간다.

        출력은 증분 EEF delta (dx dy dz + 회전벡터). 회전은 z 축(yaw)만 쓴다.
        """
        steps = np.zeros((n_steps, 6))
        p = anchor.p.copy()
        yaw = float(log_so3(anchor.q)[2])
        s = float(np.dot(p - self.start, self.dir))  # 선 위 진행 거리
        for k in range(n_steps):
            s += self.speed * dt_s
            goal = self.seam_point(s)
            delta = (goal - p) * self.gain
            n = float(np.linalg.norm(delta))
            if n > self.max_step_m:
                delta = delta * (self.max_step_m / n)
            steps[k, :3] = delta
            p = p + delta

            if self.align_yaw:
                dyaw = (self.seam_yaw(s) - yaw) * self.yaw_gain
                dyaw = float(np.clip(dyaw, -self.max_step_rad, self.max_step_rad))
                steps[k, 5] = dyaw
                yaw += dyaw
        return steps


class FakeAiNode:
    def __init__(
        self,
        planner: LinePlanner,
        infer_ms: float = 100.0,
        jitter_ms: float = 30.0,
        dropout_p: float = 0.05,
        n_steps: int = 10,
        dt_ms: float = 33.3,
        anchor_mode: AnchorMode = AnchorMode.OBS_POSE,
        policy_id: int = 1,
        seed: int = 0,
    ) -> None:
        self.planner = planner
        self.infer_ms = infer_ms
        self.jitter_ms = jitter_ms
        self.dropout_p = dropout_p
        self.n_steps = n_steps
        self.dt_ns = int(dt_ms * 1e6)
        self.anchor_mode = anchor_mode
        self.policy_id = policy_id
        self.rng = np.random.default_rng(seed)
        self.seq_id = 0

    def infer_delay_ns(self) -> int:
        d = self.rng.normal(self.infer_ms, self.jitter_ms)
        return int(max(5.0, d) * 1e6)

    def make_chunk(self, snap, t_obs_ns: int, t_elapsed: float) -> ActionChunk:
        """스냅샷 하나로부터 청크를 만든다."""
        if self.anchor_mode == AnchorMode.COMMIT_END and snap.commit.n > 0:
            anchor = Pose.from_array(snap.commit.poses[snap.commit.n - 1])
        else:
            anchor = Pose.from_array(snap.measured)
        steps = self.planner.plan(anchor, self.n_steps, self.dt_ns * NS, t_elapsed)
        self.seq_id += 1
        return ActionChunk(
            seq_id=self.seq_id,
            snap_id=snap.snap_id,
            t_obs_ns=t_obs_ns,
            anchor_mode=self.anchor_mode,
            policy_id=self.policy_id,
            dt_ns=self.dt_ns,
            steps=steps,
            eef=np.ones(self.n_steps, dtype=np.uint8),
        )

    def drop(self) -> bool:
        return bool(self.rng.random() < self.dropout_p)


# ----------------------------------------------------------------------
def main() -> None:  # pragma: no cover - 실행 스크립트
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="ipc:///tmp/pac_action")
    ap.add_argument("--snapshots", default="ipc:///tmp/pac_snapshot")
    ap.add_argument("--infer-ms", type=float, default=100.0)
    ap.add_argument("--jitter-ms", type=float, default=30.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--anchor", choices=["obs", "commit"], default="obs")
    ap.add_argument("--duration", type=float, default=20.0)
    args = ap.parse_args()

    from control_layer.transport.zmq_transport import ZmqPublisher, ZmqReceiver

    tx = ZmqPublisher(args.endpoint, bind=True)
    node = FakeAiNode(
        LinePlanner(start=np.array([0.0, 0.0, 0.0]), direction=np.array([1.0, 0.0, 0.0])),
        infer_ms=args.infer_ms,
        jitter_ms=args.jitter_ms,
        dropout_p=args.dropout,
        anchor_mode=AnchorMode.COMMIT_END if args.anchor == "commit" else AnchorMode.OBS_POSE,
    )

    latest = {}

    def on_snapshot(payload: bytes, t_ns: int) -> None:
        latest["snap"] = decode_snapshot(payload)
        latest["t"] = t_ns

    rx = ZmqReceiver(args.snapshots, bind=False)
    rx.start(on_snapshot)

    t0 = time.monotonic()
    print(f"[fake-ai] publishing to {args.endpoint}, listening {args.snapshots}")
    try:
        while time.monotonic() - t0 < args.duration:
            snap = latest.get("snap")
            if snap is None:
                time.sleep(0.01)
                continue
            t_obs = time.monotonic_ns()  # 이 시점 이미지를 봤다고 가정
            delay = node.infer_delay_ns()
            time.sleep(delay * NS)  # 추론 중...
            if node.drop():
                print("[fake-ai] dropped one chunk (추론 실패 시뮬레이션)")
                continue
            chunk = node.make_chunk(snap, t_obs, time.monotonic() - t0)
            tx.send(encode_chunk(chunk))
    except KeyboardInterrupt:
        pass
    finally:
        rx.stop()
        tx.close()
        print("[fake-ai] done")


if __name__ == "__main__":  # pragma: no cover
    main()
