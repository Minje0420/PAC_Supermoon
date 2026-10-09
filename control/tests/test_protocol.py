import numpy as np

from control_layer.geometry.se3 import Pose
from control_layer.protocol.chunk_codec import CHUNK_SIZE, decode_chunk, encode_chunk
from control_layer.protocol.messages import (
    ActionChunk,
    AnchorMode,
    CommitTrajectory,
    ControlMode,
    StateSnapshot,
)
from control_layer.protocol.snapshot_codec import SNAPSHOT_SIZE, decode_snapshot, encode_snapshot


def make_chunk(n=5):
    rng = np.random.default_rng(1)
    return ActionChunk(
        seq_id=42,
        snap_id=7,
        t_obs_ns=123_456_789,
        anchor_mode=AnchorMode.COMMIT_END,
        policy_id=1,
        dt_ns=33_333_333,
        steps=rng.normal(0, 0.001, (n, 6)),
        eef=(np.arange(n) % 2).astype(np.uint8),
    )


def test_chunk_roundtrip():
    c = make_chunk()
    buf = encode_chunk(c)
    assert len(buf) == CHUNK_SIZE
    d = decode_chunk(buf)
    assert d.seq_id == c.seq_id and d.snap_id == c.snap_id
    assert d.t_obs_ns == c.t_obs_ns and d.dt_ns == c.dt_ns
    assert d.anchor_mode == AnchorMode.COMMIT_END and d.policy_id == 1
    assert np.allclose(d.steps, c.steps)
    assert np.array_equal(d.eef, c.eef)


def test_chunk_fixed_size_regardless_of_steps():
    assert len(encode_chunk(make_chunk(1))) == len(encode_chunk(make_chunk(60)))


def test_snapshot_roundtrip():
    poses = np.tile(Pose().as_array(), (4, 1))
    poses[:, 0] = [0.0, 0.01, 0.02, 0.03]
    s = StateSnapshot(
        snap_id=9,
        t_meas_ns=1_000,
        measured=Pose(np.array([0.1, 0.2, 0.3])).as_array(),
        commit=CommitTrajectory(t_start_ns=1_000, dt_ns=10_000_000, poses=poses),
        t_infer_hat_ns=95_000_000,
        jitter_ns=12_000_000,
        mode=ControlMode.TRACKING,
    )
    buf = encode_snapshot(s)
    assert len(buf) == SNAPSHOT_SIZE
    d = decode_snapshot(buf)
    assert d.snap_id == 9 and d.mode == ControlMode.TRACKING
    assert d.commit.n == 4
    assert np.allclose(d.commit.poses[:, 0], [0.0, 0.01, 0.02, 0.03])
    assert d.commit.t_end_ns == 1_000 + 3 * 10_000_000
