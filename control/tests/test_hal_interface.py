"""HAL 경계 테스트.

    1. capabilities() 가 제어 계층 설정에 반영되는가 (항상 보수적인 쪽으로)
    2. ok=False / 상태 정지를 FAULT 로 올리고, 그 뒤에도 명령은 계속 나가는가
    3. resume() 으로 복귀되는가
"""

from pathlib import Path

import numpy as np

from control_layer.geometry.se3 import Pose
from control_layer.hal_client.base import HalClient, RobotCapabilities, RobotState
from control_layer.hal_client.sim_hal import SimHal, SimParams
from control_layer.ingest.receive_buffer import ChunkReceiveBuffer
from control_layer.loop.clock import SimClock
from control_layer.loop.rt_loop import ControlLoop, LoopConfig
from control_layer.policy import PolicyTable
from control_layer.protocol.messages import ControlMode
from control_layer.transport.loopback import LoopbackBus, LoopbackReceiver

CONFIG = Path(__file__).resolve().parents[1] / "config" / "chunk_policy.json"


class FakeHal(HalClient):
    """테스트용: 상태와 사양을 마음대로 조작한다."""

    def __init__(self, caps: RobotCapabilities | None = None):
        self._caps = caps or RobotCapabilities()
        self.ok = True
        self.note = ""
        self.freeze_time = False   # True 면 t_ns 를 갱신하지 않는다 (HAL 이 멈춘 상황)
        self.pose = Pose()
        self.sent: list = []
        self._t = 0

    def capabilities(self) -> RobotCapabilities:
        return self._caps

    def read_state(self, now_ns: int) -> RobotState:
        if not self.freeze_time:
            self._t = now_ns
        return RobotState(t_ns=self._t, pose=self.pose, ok=self.ok, note=self.note)

    def send_target(self, now_ns: int, pose: Pose, eef: int) -> None:
        self.sent.append((now_ns, pose.p.copy(), int(eef)))


def build(hal, **cfg):
    policies = PolicyTable.load(CONFIG)
    ingest = ChunkReceiveBuffer(LoopbackReceiver(LoopbackBus()), policies)
    loop = ControlLoop(hal, ingest, policies, LoopConfig(default_policy_id=1, **cfg))
    clock = SimClock()
    now = clock.start()
    loop.setup(now)
    return loop, clock


# ----------------------------------------------------------------------
def test_capabilities_tighten_limits_never_loosen():
    """로봇이 느리면 제어 계층도 느려진다. 반대로 로봇이 빠르다고 풀어주지는 않는다."""
    slow = RobotCapabilities(name="slow", v_max=0.05, a_max=0.5, w_max=0.4, alpha_max=5.0,
                             workspace_min=(-0.1, -0.1, 0.0), workspace_max=(0.1, 0.1, 0.2))
    loop, _ = build(FakeHal(slow))
    assert loop.limiter.v_max == 0.05 and loop.limiter.w_max == 0.4
    assert loop.validator.v_max == 0.05        # 검증 한계도 같이 조인다
    pol = loop.policies.get(1)
    assert pol.workspace_max[0] == 0.1         # 작업공간은 교집합
    assert pol.workspace_min[2] == 0.0

    fast = RobotCapabilities(name="fast", v_max=9.9, a_max=99.0, w_max=9.9, alpha_max=99.0)
    loop2, _ = build(FakeHal(fast))
    assert loop2.limiter.v_max == 0.30         # config 기본값보다 풀어주지 않는다
    assert loop2.limiter.a_max == 3.0


def test_admittance_disabled_without_force_sensor():
    from control_layer.compliance.admittance import AdmittanceParams

    caps = RobotCapabilities(supports_force=False)
    loop, _ = build(FakeHal(caps), admittance=AdmittanceParams(enabled=True))
    assert loop.admittance.p.enabled is False
    assert "admittance_disabled:no_force_sensor" in loop.events

    caps2 = RobotCapabilities(supports_force=True)
    loop2, _ = build(FakeHal(caps2), admittance=AdmittanceParams(enabled=True))
    assert loop2.admittance.p.enabled is True


def test_capabilities_json_roundtrip(tmp_path):
    from control_layer.hal_client.template_hal import example_caps_json

    p = tmp_path / "robot.json"
    p.write_text(example_caps_json(), encoding="utf-8")
    caps = RobotCapabilities.from_json(p)
    assert caps.name == "so101-leader" and caps.dof == 6
    assert caps.v_max == 0.15 and caps.control_period_ns == 2_000_000
    assert caps.workspace_max == (0.30, 0.30, 0.35)
    assert "so101" in caps.urdf


def test_slow_hal_is_reported():
    caps = RobotCapabilities(control_period_ns=5_000_000)  # 200 Hz 로봇인데 루프는 1 kHz
    loop, _ = build(FakeHal(caps))
    assert "hal_slower_than_loop" in loop.events


# ----------------------------------------------------------------------
def test_not_ok_goes_to_fault_but_keeps_commanding():
    """서보 에러/통신 단절 -> FAULT. 단, 명령 송신 자체는 멈추지 않는다(마지막 값 유지)."""
    hal = FakeHal()
    loop, clock = build(hal, hal_fault_after=3)
    for _ in range(10):
        loop.tick(clock.wait_next())
    assert loop.mode.mode != ControlMode.FAULT

    hal.ok = False
    hal.note = "servo_overcurrent"
    for _ in range(2):
        loop.tick(clock.wait_next())
    assert loop.mode.mode != ControlMode.FAULT   # 한두 번 튀는 건 무시
    loop.tick(clock.wait_next())
    assert loop.mode.mode == ControlMode.FAULT
    assert loop.events.get("hal_fault:servo_overcurrent") == 1

    n_before = len(hal.sent)
    for _ in range(20):
        loop.tick(clock.wait_next())
    assert len(hal.sent) == n_before + 20        # FAULT 여도 매 틱 명령은 나간다
    assert hal.sent[-1][2] == 0                  # EEF 는 안전값(펌프 OFF)


def test_stale_state_goes_to_fault():
    """HAL 이 살아있다고 하면서 측정 시각을 갱신하지 않으면 그것도 이상이다."""
    hal = FakeHal()
    loop, clock = build(hal, hal_stale_after_ms=20.0)
    for _ in range(10):
        loop.tick(clock.wait_next())
    hal.freeze_time = True
    for _ in range(40):  # 40 ms > 20 ms
        loop.tick(clock.wait_next())
    assert loop.mode.mode == ControlMode.FAULT
    assert "hal_fault:state_stale" in loop.events


def test_resume_recovers_only_when_hal_is_healthy():
    hal = FakeHal()
    loop, clock = build(hal, hal_fault_after=1)
    now = clock.wait_next()
    hal.ok = False
    loop.tick(now)
    assert loop.mode.mode == ControlMode.FAULT

    assert loop.resume(clock.wait_next()) is False      # 아직 고장 중이면 복귀 거부
    hal.ok = True
    hal.pose = Pose(np.array([0.1, 0.0, 0.0]))
    assert loop.resume(clock.wait_next()) is True
    assert loop.mode.mode != ControlMode.FAULT
    # 복귀 지점은 현재 측정 pose (명령이 점프하지 않는다)
    row = loop.tick(clock.wait_next())
    assert abs(row.cmd_x - 0.1) < 1e-6


class UnreachableHal(FakeHal):
    """x 가 limit_x 를 넘는 목표를 받으면 IK 실패처럼 ok=False 를 붙잡고 있는 HAL."""

    def __init__(self, limit_x: float):
        super().__init__()
        self.limit_x = limit_x
        self.ok = True

    def send_target(self, now_ns: int, pose: Pose, eef: int) -> None:
        super().send_target(now_ns, pose, eef)
        self.ok = bool(pose.p[0] <= self.limit_x + 1e-9)
        self.note = "" if self.ok else "ik_unreachable"


def test_resume_is_not_blocked_by_an_unreachable_held_target():
    """IK 실패로 FAULT -> FAULT 동안 계속 보내던 목표가 원인이면, resume 이 목표를 측정 pose 로
    옮겨 HAL 이 회복할 수 있어야 한다 (예전에는 영원히 복귀 불가)."""
    hal = UnreachableHal(limit_x=0.05)
    loop, clock = build(hal, hal_fault_after=1)
    # 유지 목표를 도달 불가 지점으로 만든다 (AI 궤적이 범위 끝을 넘은 상황 흉내)
    loop.player.hold_pose(Pose(np.array([0.10, 0.0, 0.0])), eef=0)
    loop.filter.reset(loop.player.cmd_pose)
    loop.limiter.reset(loop.player.cmd_pose)
    for _ in range(3):
        loop.tick(clock.wait_next())
    assert loop.mode.mode == ControlMode.FAULT

    # 첫 resume: HAL 이 아직 ok=False 라 거부되지만, 유지 목표는 측정 pose(원점)로 옮겨진다
    assert loop.resume(clock.wait_next()) is False
    loop.tick(clock.wait_next())
    assert abs(hal.sent[-1][1][0]) < 1e-9 and hal.ok
    # HAL 이 회복했으므로 두 번째 resume 은 성공
    assert loop.resume(clock.wait_next()) is True
    assert loop.mode.mode != ControlMode.FAULT


def test_sim_hal_declares_capabilities():
    caps = SimHal(Pose(), SimParams()).capabilities()
    assert caps.control_mode == "pose" and caps.eef_type == "binary"
    assert caps.supports_force is False


def test_yaw_only_robot_drops_small_tilt_and_rejects_large_tilt():
    """5축 로봇(yaw_only): 못 맞추는 회전 성분 중 잡음 수준은 걷어내고, 큰 것은 거부한다."""
    from control_layer.protocol.messages import ActionChunk, AnchorMode

    loop, clock = build(FakeHal(RobotCapabilities(orientation="yaw_only")))
    assert loop.validator.orientation == "yaw_only"
    assert "orientation_limited:yaw_only" in loop.events
    now = clock.wait_next()
    loop.tick(now)

    def chunk(seq, wx):
        steps = np.zeros((5, 6))
        steps[:, 0] = 0.001
        steps[:, 3] = wx       # 로봇이 못 맞추는 기울기
        steps[:, 5] = 0.01     # yaw 는 그대로 통과
        return ActionChunk(seq_id=seq, t_obs_ns=now, anchor_mode=AnchorMode.OBS_POSE, policy_id=1,
                           dt_ns=33_000_000, steps=steps, eef=np.ones(5, dtype=np.uint8))

    small = chunk(1, 0.002)
    loop.ingest.inject(small, t_recv_ns=now)
    got = loop.ingest.poll()
    assert got is not None
    assert np.all(got.steps[:, 3:5] == 0.0) and np.all(got.steps[:, 5] == 0.01)
    assert loop.validator.n_rot_projected == 1

    loop.ingest.inject(chunk(2, 0.03), t_recv_ns=now)
    assert loop.ingest.poll() is None
    assert loop.ingest.stats.rejected.get("rot_axis_unsupported") == 1


def test_full_orientation_robot_keeps_rotation():
    from control_layer.protocol.messages import ActionChunk, AnchorMode

    loop, clock = build(FakeHal(RobotCapabilities(orientation="full")))
    now = clock.wait_next()
    steps = np.zeros((5, 6))
    steps[:, 3] = 0.03
    loop.ingest.inject(ActionChunk(seq_id=1, t_obs_ns=now, anchor_mode=AnchorMode.OBS_POSE, policy_id=1,
                                   dt_ns=33_000_000, steps=steps, eef=np.ones(5, dtype=np.uint8)), t_recv_ns=now)
    got = loop.ingest.poll()
    assert got is not None and np.all(got.steps[:, 3] == 0.03)
