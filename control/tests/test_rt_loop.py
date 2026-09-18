"""제어 계층 전체 파이프라인 통합 테스트 (가상 시간).

여기서 확인하는 것
    1. 지연/지터가 있어도 추적 오차가 작게 유지되는가
    2. AI 가 끊기면 안전하게 감속 -> 정지 -> FAULT 로 가는가 (펌프 OFF 포함)
    3. 약속(commit) 기준 청크(AnchorMode.COMMIT_END)가 건너뛰기를 없애는가
    4. 늦게 도착한(오래된) 청크가 거부되는가
"""

from pathlib import Path

import numpy as np

from control_layer.geometry.se3 import Pose
from control_layer.hal_client.sim_hal import SimHal, SimParams
from control_layer.ingest.receive_buffer import ChunkReceiveBuffer
from control_layer.loop.clock import SimClock
from control_layer.loop.rt_loop import ControlLoop, LoopConfig
from control_layer.policy import PolicyTable
from control_layer.protocol.messages import ActionChunk, AnchorMode, ControlMode
from control_layer.transport.loopback import LoopbackBus, LoopbackReceiver

CONFIG = Path(__file__).resolve().parents[1] / "config" / "chunk_policy.json"
MS = 1_000_000


def build_loop(sim_delay_ms=5.0, tau_s=0.02):
    policies = PolicyTable.load(CONFIG)
    hal = SimHal(Pose(np.zeros(3)), SimParams(delay_ms=sim_delay_ms, tau_s=tau_s))
    ingest = ChunkReceiveBuffer(LoopbackReceiver(LoopbackBus()), policies)
    loop = ControlLoop(hal, ingest, policies, LoopConfig(default_policy_id=1))
    clock = SimClock()
    return loop, clock, hal


def line_steps(anchor: Pose, n=10, dt_s=0.0333, speed=0.02):
    """x 방향 직선을 속도 speed 로 따라가는 증분 delta."""
    steps = np.zeros((n, 6))
    steps[:, 0] = speed * dt_s
    return steps


def test_tracking_with_latency_and_jitter():
    loop, clock, _ = build_loop()
    now = clock.start()
    loop.setup(now)

    rng = np.random.default_rng(3)
    seq = 0
    next_capture = now
    pending = []  # (도착 시각, t_obs)
    for _ in range(4000):  # 4 초
        now = clock.wait_next()

        # 30 Hz 로 촬영 -> 지연 후 도착
        if now >= next_capture:
            latency = int(max(30.0, rng.normal(100.0, 25.0)) * MS)
            pending.append((now + latency, now))
            next_capture = now + 33 * MS

        while pending and pending[0][0] <= now:
            _, t_obs = pending.pop(0)
            anchor = loop.history.sample(t_obs)
            if anchor is None:
                continue
            seq += 1
            chunk = ActionChunk(
                seq_id=seq,
                snap_id=0,
                t_obs_ns=t_obs,
                anchor_mode=AnchorMode.OBS_POSE,
                policy_id=1,
                dt_ns=33 * MS,
                steps=line_steps(anchor),
                eef=np.ones(10, dtype=np.uint8),
            )
            loop.ingest.inject(chunk, t_recv_ns=now)

        loop.tick(now)

    summary = loop.log.summary()
    assert loop.events.get("chunk_accepted", 0) > 80
    assert summary["track_err_p95_mm"] < 3.0  # 지연이 있어도 추적 오차가 작다
    assert loop.mode.mode in (ControlMode.TRACKING, ControlMode.DRAINING)
    assert loop.latency.p95_ms > 50.0  # 지연 추정이 실제 지연을 따라간다


def test_drains_and_holds_when_ai_stops():
    """RT 가 할 일을 다 했는데 AI 가 안 오면: 감속 -> 정지 -> (2초 후) FAULT."""
    loop, clock, _ = build_loop()
    now = clock.start()
    loop.setup(now)

    anchor = Pose(np.zeros(3))
    chunk = ActionChunk(
        seq_id=1,
        t_obs_ns=now,
        anchor_mode=AnchorMode.OBS_POSE,
        policy_id=1,
        dt_ns=33 * MS,
        steps=line_steps(anchor),
        eef=np.ones(10, dtype=np.uint8),
    )
    loop.ingest.inject(chunk, t_recv_ns=now)

    rates, modes, eefs = [], [], []
    for _ in range(1200):  # 1.2 초 (청크는 0.33 초 분량)
        now = clock.wait_next()
        row = loop.tick(now)
        rates.append(row.rate)
        modes.append(row.mode)
        eefs.append(row.eef)

    assert max(rates) > 0.9  # 정상 재생 구간이 있었고
    assert rates[-1] == 0.0  # 결국 멈춘다
    assert ControlMode.DRAINING in modes  # 급정지가 아니라 감속을 거친다
    assert loop.mode.mode == ControlMode.HOLDING
    assert eefs[-1] == 0  # 멈춘 뒤 펌프 OFF (safe_eef)

    # 감속이 부드러운가: 명령 속도의 변화가 제한 안에 있다
    cmds = np.array([[r.cmd_x, r.cmd_y, r.cmd_z] for r in loop.log.rows])
    v = np.linalg.norm(np.diff(cmds, axis=0), axis=1) / 0.001
    assert np.max(np.abs(np.diff(v))) / 0.001 < 5.0  # 가속도 < 5 m/s^2

    # HOLD 가 2 초 지속되면 FAULT
    for _ in range(2200):
        now = clock.wait_next()
        loop.tick(now)
    assert loop.mode.mode == ControlMode.FAULT


def test_commit_end_anchor_removes_skipping():
    """약속 끝 pose 기준으로 계획하면 건너뛸 스텝이 사라진다."""
    loop, clock, _ = build_loop()
    now = clock.start()
    loop.setup(now)

    seq = 0
    pending = []
    next_capture = now
    for _ in range(3000):
        now = clock.wait_next()
        if now >= next_capture:
            rec = loop.registry.latest()
            if rec is not None:
                pending.append((now + 100 * MS, rec.snapshot))
            next_capture = now + 33 * MS
        while pending and pending[0][0] <= now:
            _, snap = pending.pop(0)
            anchor = Pose.from_array(snap.commit.poses[snap.commit.n - 1])
            seq += 1
            loop.ingest.inject(
                ActionChunk(
                    seq_id=seq,
                    snap_id=snap.snap_id,
                    t_obs_ns=snap.t_meas_ns,
                    anchor_mode=AnchorMode.COMMIT_END,
                    policy_id=1,
                    dt_ns=33 * MS,
                    steps=line_steps(anchor),
                    eef=np.ones(10, dtype=np.uint8),
                ),
                t_recv_ns=now,
            )
        loop.tick(now)

    assert loop.events.get("chunk_accepted", 0) > 50
    # 건너뛴 청크가 거의 없어야 한다
    assert loop.events.get("skipped_steps", 0) <= loop.events["chunk_accepted"] * 0.2
    assert loop.log.summary()["track_err_p95_mm"] < 3.0


def test_stale_chunk_is_rejected():
    """max_age 를 넘긴 청크는 폐기한다."""
    loop, clock, _ = build_loop()
    now = clock.start()
    loop.setup(now)
    for _ in range(500):
        now = clock.wait_next()
        loop.tick(now)

    old_t_obs = now - 500 * MS  # 정책 max_age = 300 ms
    loop.ingest.inject(
        ActionChunk(
            seq_id=99,
            t_obs_ns=old_t_obs,
            anchor_mode=AnchorMode.OBS_POSE,
            policy_id=1,
            dt_ns=33 * MS,
            steps=line_steps(Pose()),
            eef=np.ones(10, dtype=np.uint8),
        ),
        t_recv_ns=now,
    )
    assert loop.ingest.stats.rejected.get("too_old", 0) == 1
    assert loop.ingest.poll() is None  # mailbox 에 들어가지도 않는다
