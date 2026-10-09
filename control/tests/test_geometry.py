import numpy as np

from control_layer.geometry.se3 import (
    Pose,
    apply_delta_world,
    exp_so3,
    log_so3,
    pose_minus,
    quat_mul,
    quat_rotate,
    slerp,
)


def test_exp_log_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(100):
        w = rng.normal(0, 1, 3)
        if np.linalg.norm(w) > np.pi:  # log 는 최단 회전을 돌려주므로 |w| <= pi 로 제한
            w = w / np.linalg.norm(w) * (np.pi * 0.9)
        assert np.allclose(log_so3(exp_so3(w)), w, atol=1e-9)


def test_small_angle():
    w = np.array([1e-10, 0.0, 0.0])
    assert np.allclose(log_so3(exp_so3(w)), w, atol=1e-12)


def test_rotation_is_not_additive():
    """회전 벡터를 더하는 것과 회전을 합성하는 것은 다르다 (증분 delta 처리 시 주의)."""
    a = np.array([0.0, 0.0, np.pi / 2])
    b = np.array([0.0, np.pi / 2, 0.0])
    composed = quat_mul(exp_so3(b), exp_so3(a))
    naive = exp_so3(a + b)
    assert not np.allclose(log_so3(composed), log_so3(naive), atol=1e-3)


def test_apply_delta_world_left_multiply():
    """월드 기준 왼쪽 곱: z축 90도 회전 후 x축이 y축으로 간다."""
    pose = Pose(np.zeros(3), exp_so3(np.array([0.0, 0.0, 0.0])))
    rotated = apply_delta_world(pose, np.zeros(3), np.array([0.0, 0.0, np.pi / 2]))
    x_axis = quat_rotate(rotated.q, np.array([1.0, 0.0, 0.0]))
    assert np.allclose(x_axis, [0.0, 1.0, 0.0], atol=1e-9)


def test_pose_minus_inverse():
    a = Pose(np.array([0.1, -0.2, 0.3]), exp_so3(np.array([0.2, 0.1, -0.3])))
    b = Pose(np.array([-0.05, 0.4, 0.1]), exp_so3(np.array([-0.1, 0.25, 0.05])))
    dp, dw = pose_minus(a, b)
    back = apply_delta_world(b, dp, dw)
    assert np.allclose(back.p, a.p, atol=1e-12)
    assert np.allclose(log_so3(quat_mul(back.q, np.array([-a.q[0], -a.q[1], -a.q[2], a.q[3]]))), 0, atol=1e-9)


def test_slerp_endpoints():
    q0 = exp_so3(np.array([0.0, 0.0, 0.0]))
    q1 = exp_so3(np.array([0.0, 0.0, 1.0]))
    assert np.allclose(slerp(q0, q1, 0.0), q0, atol=1e-12)
    assert np.allclose(slerp(q0, q1, 1.0), q1, atol=1e-12)
    mid = slerp(q0, q1, 0.5)
    assert np.allclose(log_so3(mid), [0.0, 0.0, 0.5], atol=1e-9)
