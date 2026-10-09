import numpy as np

from control_layer.geometry.se3 import Pose, exp_so3, log_so3, quat_conj, quat_mul
from control_layer.protocol.messages import ActionChunk
from control_layer.trajectory.chunk_track import ChunkTrack

DT = 50_000_000  # 50 ms


def line_chunk(n=10, dx=0.005):
    steps = np.zeros((n, 6))
    steps[:, 0] = dx  # 직전 스텝 기준 증분
    return ActionChunk(seq_id=1, dt_ns=DT, steps=steps, eef=np.ones(n, dtype=np.uint8))


def test_incremental_to_cumulative():
    """증분 delta 는 수신 시 한 번만 누적으로 바뀐다."""
    track = ChunkTrack(line_chunk(), Pose(np.array([0.1, 0.0, 0.0])), anchor_time_ns=0)
    assert np.isclose(track.pos[0, 0], 0.1)
    assert np.isclose(track.pos[10, 0], 0.1 + 0.05)
    assert np.allclose(np.diff(track.pos[:, 0]), 0.005)


def test_rotation_accumulates_by_composition():
    n = 4
    steps = np.zeros((n, 6))
    steps[:, 5] = np.pi / 8  # 매 스텝 z 축으로 22.5도
    chunk = ActionChunk(seq_id=1, dt_ns=DT, steps=steps, eef=np.zeros(n, dtype=np.uint8))
    track = ChunkTrack(chunk, Pose(), anchor_time_ns=0)
    total = log_so3(quat_mul(track.quat[n], quat_conj(track.quat[0])))
    assert np.allclose(total, [0, 0, n * np.pi / 8], atol=1e-9)


def test_time_alignment_skips_past_steps():
    """궤적의 로컬 시각으로 샘플링하면 지나간 스텝은 자동으로 건너뛴다."""
    track = ChunkTrack(line_chunk(), Pose(), anchor_time_ns=0)
    # 120 ms 늦게 도착 -> 2.4 스텝이 지나갔다
    s = track.sample(120_000_000)
    assert np.isclose(track.phase(120_000_000), 2.4)
    assert 0.010 < s.pose.p[0] < 0.015
    assert s.lin_vel[0] > 0


def test_sample_clamps_at_end_no_extrapolation():
    track = ChunkTrack(line_chunk(), Pose(), anchor_time_ns=0)
    end = track.end_time_ns()
    s = track.sample(end + 1_000_000_000)
    assert np.isclose(s.pose.p[0], 0.05)
    assert np.allclose(s.lin_vel, 0.0)  # 외삽 금지


def test_eef_uses_latest_state_when_skipping():
    """건너뛴 구간에 들어 있던 이산 신호 전환을 놓치지 않는다."""
    n = 6
    steps = np.zeros((n, 6))
    steps[:, 0] = 0.001
    eef = np.array([0, 0, 1, 1, 1, 1], dtype=np.uint8)  # 스텝 2 에서 펌프 ON
    chunk = ActionChunk(seq_id=1, dt_ns=DT, steps=steps, eef=eef)
    track = ChunkTrack(chunk, Pose(), anchor_time_ns=0, anchor_eef=0)
    assert track.sample(0).eef == 0
    # 스텝 0~3 을 건너뛰고 4번째 구간부터 재생 -> ON 상태가 유지되어야 한다
    assert track.sample(int(3.5 * DT)).eef == 1


def test_velocity_is_continuous_across_knots():
    """knot 경계에서 속도가 튀지 않는다 (선형보간을 쓰면 여기서 실패한다).

    궤적의 시작/끝점은 제외한다. 끝에서 멈추는 것은 RateScaler 가 미리 감속해서
    처리하는 문제이고, 여기서는 knot 사이의 연속성만 본다.
    """
    track = ChunkTrack(line_chunk(), Pose(), anchor_time_ns=0)
    ts = np.linspace(0.01 * track.duration_s, 0.99 * track.duration_s, 500)
    v = np.array([track.sample(int(t * 1e9)).lin_vel[0] for t in ts])
    assert np.max(np.abs(np.diff(v))) < 0.02  # 속도 점프 없음
