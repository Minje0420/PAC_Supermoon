"""AI -> 제어 다리 검증 (pac2026_dataset ai_layer/tools/chunk_bridge_test.py 를 옮긴 것).

  1. 청크 조립 -> 인코딩 -> 디코딩이 필드/바이트 크기 그대로인가 (3177 / 3695 byte)
  2. 한계 클립: 스텝이 잘리는가, 방향은 유지되는가
  3. eef 매핑 스위치 4종
  4. 스냅샷 -> state9 -> pose7 왕복, COMMIT_END/OBS_POSE 선택
  5. 클립한 청크는 제어 계층 ChunkValidator 를 통과하고, 클립 안 한 큰 스텝은 거부되는가
  6. pac2026-server 의 규약 복사본(ai_layer/control_bridge/protocol.py)과 바이트 일치
     서버 저장소는 PAC_SERVER_DIR(기본 ../pac2026-server)에서 찾고, 없으면 건너뛴다.

실행: PYTHONPATH= .venv/bin/python -m pytest tests/test_protocol_compat.py -q
"""

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_client import protocol as P  # noqa: E402  (control/ 를 sys.path 에 올린다)
from ai_client.chunk_builder import BuildStats, ChunkLimits, EefMode, build_action_chunk, map_eef  # noqa: E402
from ai_client.snapshot_adapter import choose_anchor, pose7_to_state9, state9_to_pose7  # noqa: E402
from control_layer.ingest.validator import ChunkValidator  # noqa: E402
from control_layer.policy import PolicyTable  # noqa: E402
from control_layer.protocol.chunk_codec import CHUNK_SIZE  # noqa: E402
from control_layer.protocol.snapshot_codec import SNAPSHOT_SIZE  # noqa: E402

DT = 33_333_333
SERVER_DIR = Path(os.environ.get("PAC_SERVER_DIR", ROOT.parent / "pac2026-server"))


def make_model_chunk(T: int = 32, big: bool = False) -> np.ndarray:
    rng = np.random.default_rng(0)
    m = np.zeros((T, 7))
    m[:, :3] = rng.normal(0, 0.0008, size=(T, 3))  # |dp| 가 한계 0.005 를 우연히 넘지 않게
    m[:, 3:5] = rng.normal(0, 0.01, size=(T, 2))
    m[:, 5] = 0.0  # yaw 고정
    m[:, 6] = np.linspace(10, 90, T)  # gripper 0~100
    if big:
        m[3, :3] = [0.02, 0.0, 0.0]  # 2 cm 한 스텝 -> 한계 초과
        m[7, 3:6] = [0.0, 0.2, 0.0]  # 0.2 rad -> 한계 초과
    return m


def make_snapshot():
    q = np.array([0.1, 0.2, 0.3, 0.9])
    q /= np.linalg.norm(q)
    pose7 = np.concatenate([[0.3, -0.1, 0.12], q])
    commit = P.CommitTrajectory(t_start_ns=1, dt_ns=10_000_000, poses=np.stack([pose7, pose7 + [0.01, 0, 0, 0, 0, 0, 0]]))
    return P.StateSnapshot(snap_id=11, t_meas_ns=2, measured=pose7, commit=commit, mode=P.ControlMode.TRACKING), pose7, q


def test_chunk_roundtrip():
    m = make_model_chunk()
    t_obs = time.monotonic_ns()
    chunk = build_action_chunk(m, seq_id=7, snap_id=3, t_obs_ns=t_obs, anchor_mode=P.AnchorMode.COMMIT_END,
                               policy_id=1, dt_ns=DT, eef_mode=EefMode.GRIPPER_THRESHOLD, clip=False)
    buf = P.encode_chunk(chunk)
    assert len(buf) == CHUNK_SIZE == 3177
    back = P.decode_chunk(buf)
    assert back.seq_id == 7 and back.snap_id == 3 and back.t_obs_ns == t_obs and back.dt_ns == DT
    assert back.anchor_mode == P.AnchorMode.COMMIT_END and back.policy_id == 1 and back.n_steps == 32
    assert np.array_equal(back.steps, m[:, :6]) and np.array_equal(back.eef, (m[:, 6] >= 50).astype(np.uint8))


def test_clip_keeps_direction():
    pos_lim, rot_lim = ChunkLimits().effective(DT)
    assert abs(pos_lim - 0.005) < 1e-9 and abs(rot_lim - 0.05) < 1e-9
    st = BuildStats()
    c = build_action_chunk(make_model_chunk(big=True), seq_id=1, snap_id=1, t_obs_ns=0, dt_ns=DT, stats=st)
    pn = np.linalg.norm(c.steps[:, :3], axis=1)
    rn = np.linalg.norm(c.steps[:, 3:6], axis=1)
    assert pn.max() <= pos_lim + 1e-12 and rn.max() <= rot_lim + 1e-12
    assert st.pos_clipped_steps == 1 and st.rot_clipped_steps == 1
    assert np.allclose(c.steps[3, :3] / pn[3], [1, 0, 0])


def test_eef_modes():
    g = np.array([0, 30, 50, 90, 1.0, 0.2])
    assert map_eef(g, EefMode.OFF).sum() == 0 and map_eef(g, EefMode.ON).sum() == 6
    assert list(map_eef(g, EefMode.GRIPPER_THRESHOLD, 50)) == [0, 0, 1, 1, 0, 0]
    assert list(map_eef(g[4:], EefMode.FROM_CHANNEL)) == [1, 0]


def test_snapshot_adapter():
    snap, pose7, q = make_snapshot()
    p7 = state9_to_pose7(pose7_to_state9(pose7))
    assert np.allclose(p7[:3], pose7[:3]) and (np.allclose(p7[3:], q, atol=1e-6) or np.allclose(p7[3:], -q, atol=1e-6))
    a = choose_anchor(snap, P.AnchorMode.COMMIT_END)
    assert a.anchor_mode == P.AnchorMode.COMMIT_END and abs(a.state9[0] - 0.31) < 1e-6 and a.snap_id == 11
    b = choose_anchor(P.StateSnapshot(snap_id=12, measured=pose7), P.AnchorMode.COMMIT_END)
    assert b.anchor_mode == P.AnchorMode.OBS_POSE and abs(b.state9[0] - 0.30) < 1e-6  # commit 없으면 강등
    sbuf = P.encode_snapshot(snap)
    assert len(sbuf) == SNAPSHOT_SIZE == 3695
    back = P.decode_snapshot(sbuf)
    assert back.snap_id == 11 and back.commit.n == 2 and np.allclose(back.measured, pose7)


def test_validator_accepts_clipped_rejects_raw():
    policy = PolicyTable.load(ROOT / "control" / "config" / "chunk_policy.json").get(1)
    clipped = build_action_chunk(make_model_chunk(big=True), seq_id=1, snap_id=1, t_obs_ns=time.monotonic_ns(), dt_ns=DT)
    v = ChunkValidator(v_max=0.15, w_max=1.5).check_chunk(P.decode_chunk(P.encode_chunk(clipped)), time.monotonic_ns(), policy)
    assert v.ok, v.reason
    raw = build_action_chunk(make_model_chunk(big=True), seq_id=2, snap_id=1, t_obs_ns=time.monotonic_ns(), dt_ns=DT, clip=False)
    v2 = ChunkValidator(v_max=0.15, w_max=1.5).check_chunk(P.decode_chunk(P.encode_chunk(raw)), time.monotonic_ns(), policy)
    assert not v2.ok and v2.reason in ("step_pos_limit", "step_speed_limit")


def test_server_protocol_copy_byte_identical():
    path = SERVER_DIR / "ai_layer" / "control_bridge" / "protocol.py"
    if not path.exists():
        pytest.skip(f"서버 저장소 없음: {path} (PAC_SERVER_DIR 로 지정)")
    spec = importlib.util.spec_from_file_location("server_protocol", path)
    S = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = S  # dataclass 가 모듈을 찾을 수 있게
    spec.loader.exec_module(S)
    assert S.CHUNK_SIZE == CHUNK_SIZE and S.SNAPSHOT_SIZE == SNAPSHOT_SIZE

    chunk = build_action_chunk(make_model_chunk(), seq_id=7, snap_id=3, t_obs_ns=123, anchor_mode=P.AnchorMode.COMMIT_END,
                               dt_ns=DT, eef_mode=EefMode.GRIPPER_THRESHOLD)
    buf = P.encode_chunk(chunk)
    sc = S.decode_chunk(buf)  # 서버 복사본이 원본 바이트를 읽고
    assert sc.seq_id == 7 and sc.n_steps == 32 and np.array_equal(sc.steps, chunk.steps) and np.array_equal(sc.eef, chunk.eef)
    assert S.encode_chunk(sc) == buf  # 다시 쓰면 바이트 동일

    snap, _, _ = make_snapshot()
    sbuf = P.encode_snapshot(snap)
    ss = S.decode_snapshot(sbuf)
    assert ss.snap_id == 11 and S.encode_snapshot(ss) == sbuf
