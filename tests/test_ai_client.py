"""ai_client 단위 테스트 — 로봇·서버 없이 돈다:  .venv/bin/python -m pytest tests -q"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_client.chunk_builder import ChunkLimits, EefMode, build_action_chunk  # noqa: E402
from ai_client.frame_adapter import PiperTcpToFlange  # noqa: E402
from ai_client.protocol import AnchorMode, CommitTrajectory, ControlMode, StateSnapshot, decode_chunk, decode_snapshot, encode_chunk, encode_snapshot  # noqa: E402


def test_chunk_roundtrip_and_limits():
    m = np.zeros((32, 7))
    m[:, 1] = 0.01  # 300 mm/s -> v_max 0.05 로 잘려야 한다
    m[:, 6] = 1.0
    c = build_action_chunk(m, seq_id=1, snap_id=1, t_obs_ns=0, anchor_mode=AnchorMode.COMMIT_END,
                           eef_mode=EefMode.GRIPPER_THRESHOLD, eef_threshold=0.5, limits=ChunkLimits(v_max=0.05))
    d = decode_chunk(encode_chunk(c))
    assert d.n_steps == 32 and np.all(d.eef == 1)
    assert np.linalg.norm(d.steps[:, :3], axis=1).max() <= 0.05 / 30 + 1e-9


def test_snapshot_roundtrip():
    s = StateSnapshot(snap_id=5, t_meas_ns=123, measured=np.array([0.3, 0, 0.02, 0, 0, 0, 1.0]),
                      commit=CommitTrajectory(), mode=ControlMode.TRACKING)
    d = decode_snapshot(encode_snapshot(s))
    assert d.snap_id == 5 and np.allclose(d.measured, s.measured)


def test_frame_adapter_consistency():
    ad = PiperTcpToFlange()
    pose7 = np.array([0.33, 0.04, -0.005, *R.from_euler("z", 10, degrees=True).as_quat()])
    F = ad.flange_T(pose7)
    s9 = ad.state9(pose7)
    assert np.allclose(s9[:3], F[:3, 3]) and np.allclose(s9[3:6], F[:3, 0])
    rng = np.random.default_rng(0)
    m = np.c_[rng.normal(0, 0.002, (32, 3)), rng.normal(0, 0.005, (32, 3)), np.zeros(32)]
    t = ad.chunk_to_tcp(m, pose7)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.from_quat(pose7[3:]).as_matrix(), pose7[:3]
    for k in range(32):  # TCP 증분을 적분한 궤적 == 플랜지 증분을 적분한 궤적 (같은 강체 움직임)
        T[:3, 3] += t[k, :3]
        T[:3, :3] = R.from_rotvec(t[k, 3:6]).as_matrix() @ T[:3, :3]
        F[:3, 3] += m[k, :3]
        F[:3, :3] = R.from_rotvec(m[k, 3:6]).as_matrix() @ F[:3, :3]
    assert np.allclose(T @ ad.T_tcp_flange, F, atol=1e-9)
