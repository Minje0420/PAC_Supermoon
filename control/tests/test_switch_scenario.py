"""청크 전환 시나리오 테스트.

사용자가 제시한 예시를 그대로 코드로 옮긴 것:

    이전 명령 : x 로 +5 cm 이동
    x = 3 cm 일 때 촬영(t_obs) -> 추론 시작
    추론 100 ms 동안 로봇은 x = 4 cm 까지 진행
    새 명령 : (x=3cm 기준으로) y 로 +3 cm

    world_fixed(offset_decay) 이면 최종적으로 (3, 3) cm 로 수렴해야 하고,
    그 과정에서 명령이 점프하면 안 된다.
"""

import numpy as np

from control_layer.geometry.se3 import Pose
from control_layer.protocol.messages import ActionChunk
from control_layer.trajectory.blender import OffsetBlender
from control_layer.trajectory.chunk_track import ChunkTrack
from control_layer.trajectory.player import SequencePlayer
from control_layer.trajectory.rate_scaler import RateScaler

DT_STEP = 50_000_000  # 청크 스텝 간격 50 ms
DT_LOOP = 0.001  # 1 kHz
NSL = 1_000_000


def make_chunk(n, axis, per_step, seq_id=1):
    steps = np.zeros((n, 6))
    steps[:, axis] = per_step
    return ActionChunk(seq_id=seq_id, dt_ns=DT_STEP, steps=steps, eef=np.ones(n, dtype=np.uint8))


def build_player(mode="offset_decay", tau=0.15):
    blender = OffsetBlender(tau_s=tau, mode=mode, max_corr_speed=0.25)
    rate = RateScaler(t_low_s=0.15, ramp_up_s=0.001, ramp_down_s=0.05)
    rate.reset(1.0)
    player = SequencePlayer(blender, rate)
    player.hold_pose(Pose(np.zeros(3)))
    return player


def run_scenario(mode="offset_decay", relative=False):
    """반환: (기록된 명령 궤적, 전환 인덱스, t_obs 시점 pose)

    relative=False : world_fixed. anchor = t_obs 시점 pose, 시간 정렬(건너뛰기) 수행.
    relative=True  : body_relative. anchor = 도착 시점의 현재 명령 pose, 건너뛰기 없음.
                     (제어 계층에서는 AnchorResolver 가 정책에 따라 이 선택을 한다)
    """
    player = build_player(mode=mode)

    # --- 이전 명령: x 로 +5 cm (10 스텝 x 5 mm, 0.5 s) ---
    track_a = ChunkTrack(make_chunk(10, 0, 0.005, seq_id=1), Pose(np.zeros(3)), anchor_time_ns=0)
    player.schedule(track_a, now_ns=0)

    now = 0
    cmds = []
    # x = 3 cm 가 될 때까지 재생
    while True:
        now += NSL
        out = player.tick(now, DT_LOOP)
        player.sync_cmd(out.pose, out.lin_vel, out.ang_vel)
        cmds.append(out.pose.p.copy())
        if out.pose.p[0] >= 0.03:
            break
    t_obs = now
    pose_obs = Pose(cmds[-1].copy())  # AI 가 본 pose

    # --- 추론하는 동안 100 ms 더 진행 (x = 4 cm) ---
    for _ in range(100):
        now += NSL
        out = player.tick(now, DT_LOOP)
        player.sync_cmd(out.pose, out.lin_vel, out.ang_vel)
        cmds.append(out.pose.p.copy())
    switch_idx = len(cmds)

    # --- 새 명령 도착: y 로 +3 cm ---
    if relative:
        anchor_pose, anchor_time = Pose(cmds[-1].copy()), now
    else:
        anchor_pose, anchor_time = pose_obs, t_obs
    track_b = ChunkTrack(make_chunk(10, 1, 0.003, seq_id=2), anchor_pose, anchor_time_ns=anchor_time)
    player.schedule(track_b, now_ns=now)

    for _ in range(1500):
        now += NSL
        out = player.tick(now, DT_LOOP)
        player.sync_cmd(out.pose, out.lin_vel, out.ang_vel)
        cmds.append(out.pose.p.copy())

    return np.array(cmds), switch_idx, pose_obs


def test_scenario_state_at_switch():
    cmds, switch_idx, pose_obs = run_scenario()
    assert np.isclose(pose_obs.p[0], 0.03, atol=5e-4)  # 촬영 시점 x = 3 cm
    assert np.isclose(cmds[switch_idx - 1][0], 0.04, atol=1e-3)  # 전환 시점 x = 4 cm


def test_offset_decay_converges_to_absolute_target():
    """world_fixed: 결국 AI 가 의도한 절대 목표 (3, 3) cm 위에 올라선다."""
    cmds, _, _ = run_scenario("offset_decay")
    assert np.allclose(cmds[-1][:2], [0.03, 0.03], atol=5e-4)


def test_no_command_jump_at_switch():
    """전환 순간 위치/속도가 이어진다 (C1 연속)."""
    cmds, switch_idx, _ = run_scenario("offset_decay")
    steps = np.linalg.norm(np.diff(cmds, axis=0), axis=1)
    # 1 ms 당 이동량. 재생 속도 0.1 m/s + 보정 0.25 m/s 가 상한.
    assert steps.max() < 0.5e-3
    # 전환 직전/직후의 속도가 비슷해야 한다
    before = steps[switch_idx - 3 : switch_idx - 1].mean()
    after = steps[switch_idx : switch_idx + 2].mean()
    assert abs(after - before) < 0.05e-3


def test_x_returns_backward_smoothly():
    """x 는 4 cm 를 조금 지난 뒤 3 cm 로 되돌아온다.

    전환 시점에 +x 로 0.1 m/s 로 달리고 있었으므로 즉시 멈출 수는 없다.
    '점프하지 않는다'는 것은 제동 거리만큼은 더 간다는 뜻이기도 하다.
    임계감쇠라 되돌아올 때 반대쪽으로 넘어가지는 않는다.
    """
    cmds, switch_idx, _ = run_scenario("offset_decay")
    x = cmds[switch_idx:, 0]
    assert 0.040 < x.max() < 0.043  # 제동 거리 ~1.5 mm
    assert np.isclose(x[-1], 0.03, atol=5e-4)
    assert x.min() > 0.0299  # 3 cm 아래로 내려가는 언더슛 없음
    dx = np.diff(x)
    assert np.max(np.abs(np.diff(dx))) < 2e-6  # 가속도 튐 없음


def test_relative_mode_executes_full_shape():
    """body_relative: 건너뛰지 않고 현재 위치에서 궤적 전체를 실행 -> (4, 3) cm.

    y 는 잘리지 않고 3 cm 를 모두 이동하고, x 는 전환 시점 값을 유지한다.
    (+x 로 달리던 관성 때문에 잠깐 더 나갔다가 제자리로 돌아온다)
    """
    cmds, switch_idx, _ = run_scenario("offset_decay", relative=True)
    x_at_switch = cmds[switch_idx - 1][0]
    assert np.isclose(cmds[-1][0], x_at_switch, atol=5e-4)
    assert np.isclose(cmds[-1][1], 0.03, atol=5e-4)


def test_relative_mode_has_no_position_jump():
    cmds, switch_idx, _ = run_scenario("offset_decay", relative=True)
    steps = np.linalg.norm(np.diff(cmds, axis=0), axis=1)
    assert steps.max() < 0.5e-3


def test_world_fixed_does_not_lose_skipped_progress():
    """world_fixed 는 건너뛴 만큼을 '잃어버리지' 않는다.

    절대 목표 기준이므로 건너뛴 구간은 '이미 지나갔어야 할 시간'일 뿐이고,
    최종 도달점은 그대로 (3, 3) cm 다.
    """
    cmds, _, _ = run_scenario("offset_decay")
    assert np.isclose(cmds[-1][1], 0.03, atol=5e-4)


def test_hard_switch_would_jump():
    """비교용: 블렌딩 없이 즉시 전환하면 명령이 점프한다."""
    cmds, switch_idx, _ = run_scenario("hard")
    steps = np.linalg.norm(np.diff(cmds, axis=0), axis=1)
    assert steps[switch_idx - 1 : switch_idx + 1].max() > 5e-3  # 5 mm 이상 순간 점프
