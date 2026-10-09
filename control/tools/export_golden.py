"""골든 데이터 내보내기 — Python 제어 루프를 기준으로 C++ 빠른 경로를 검증하기 위한 것.

Python ControlLoop 를 가상 시간으로 돌리면서 틱마다 기록한다.
    입력 : HAL 이 돌려준 측정 상태, 그 틱에 채택된 궤적(TrackPlan), 지연 지터, resume 호출
    출력 : HAL 로 나간 pose/eef, 모드, epoch, 재생 배율/시각, 블렌더 상태, 리미터 클램프 횟수

C++ test_golden 이 같은 입력을 FastLoop 에 넣고 출력을 비교한다 (docs/CPP_FAST_PATH.md §6).

실행
    ./.venv/bin/python tools/export_golden.py                 # 전체 -> cpp/tests/golden/*.jsonl
    ./.venv/bin/python tools/export_golden.py --only curve_tracking
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control_layer.compliance.admittance import AdmittanceParams  # noqa: E402
from control_layer.geometry.se3 import Pose  # noqa: E402
from control_layer.hal_client.base import HalClient, RobotCapabilities, RobotState  # noqa: E402
from control_layer.hal_client.sim_hal import SimHal, SimParams  # noqa: E402
from control_layer.ingest.receive_buffer import ChunkReceiveBuffer  # noqa: E402
from control_layer.loop.clock import SimClock  # noqa: E402
from control_layer.loop.rt_loop import ControlLoop, LoopConfig  # noqa: E402
from control_layer.policy import PolicyTable  # noqa: E402
from control_layer.protocol.messages import ActionChunk, AnchorMode, ControlMode  # noqa: E402
from control_layer.transport.loopback import LoopbackBus, LoopbackReceiver  # noqa: E402
from tools.fake_ai_node import FakeAiNode, LinePlanner  # noqa: E402

MS = 1_000_000


def use_reference_math() -> None:
    """Python 기준 구현의 수학 함수를 C++ 과 같은 것으로 맞춘다 (이 도구 안에서만).

    numpy 의 sin/cos/arctan2/arccos 는 SIMD 구현이라 C libm 과 마지막 비트(1 ulp)가 다를 수 있고,
    np.linalg.norm 은 BLAS 로 합산 순서가 다르다. 보통은 무시할 차이지만, 리미터가 포화된 구간에서
    회전 속도를 log(q)/dt 로 구하면서 1000 배로 키워 청크 전환(reseed)으로 되먹이기 때문에
    1e-16 이 1e-6 rad 까지 커졌다가 다시 줄어든다 (시스템은 안정, 값은 어긋남).
    이 차이는 알고리즘이 아니라 수학 라이브러리 차이이므로, 골든을 뽑을 때는 양쪽이 같은
    libm 과 같은 합산 순서를 쓰게 해서 '알고리즘이 같은지'만 1e-9 로 본다.
    (--math numpy 로 끄면 원래 차이를 볼 수 있다)
    """
    import math
    import types

    import control_layer.geometry.se3 as se3

    shim = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith("__")})
    shim.sin, shim.cos, shim.arctan2, shim.arccos = math.sin, math.cos, math.atan2, math.acos
    se3.np = shim

    orig_norm = np.linalg.norm

    def norm(v, *a, **k):
        if a or k:  # axis 지정 등은 원래 것 (검증 단계, 빠른 경로 밖)
            return orig_norm(v, *a, **k)
        acc = 0.0
        for x in np.asarray(v, dtype=float).ravel():
            acc = acc + float(x) * float(x)
        return math.sqrt(acc)

    np.linalg.norm = norm


OUT_DIR = ROOT / "cpp" / "tests" / "golden"
BLEND_MODE = {"offset_decay": 0, "shift": 1, "hard": 2}


def _f(v) -> list:
    return [float(x) for x in np.asarray(v, dtype=float).ravel()]


def _state(s: RobotState) -> dict:
    return {"t": int(s.t_ns), "pose": _f(s.pose.as_array()), "wrench": _f(s.wrench), "ok": bool(s.ok)}


# ----------------------------------------------------------------------
class RecordingHal(HalClient):
    """실제 HAL 을 감싸서 read_state 결과와 send_target 값을 기록한다."""

    def __init__(self, inner: HalClient) -> None:
        self.inner = inner
        self.reads: list = []
        self.sent: list = []

    def capabilities(self) -> RobotCapabilities:
        return self.inner.capabilities()

    def read_state(self, now_ns: int) -> RobotState:
        s = self.inner.read_state(now_ns)
        self.reads.append(_state(s))
        return s

    def send_target(self, now_ns: int, pose: Pose, eef: int) -> None:
        self.sent.append((_f(pose.as_array()), int(eef)))
        self.inner.send_target(now_ns, pose, eef)


class Recorder:
    """ControlLoop 호출을 감싸 이벤트 한 줄씩 기록한다. 시나리오는 loop 대신 이걸 부른다."""

    def __init__(self, inner_hal: HalClient, cfg: LoopConfig | None = None, policy_edit=None) -> None:
        self.policies = PolicyTable.load(ROOT / "config" / "chunk_policy.json")
        if policy_edit:
            policy_edit(self.policies)
        self.hal = RecordingHal(inner_hal)
        ingest = ChunkReceiveBuffer(LoopbackReceiver(LoopbackBus()), self.policies)
        self.loop = ControlLoop(self.hal, ingest, self.policies, cfg or LoopConfig(default_policy_id=1))
        self.loop.cfg.log_enabled = False
        self.loop.on_track_accepted = self._on_track
        # 단계별 중간값 (어긋나면 어느 블록에서 갈라졌는지 짚기 위해): 필터 입력/출력
        self._stage = {}
        f_filter = self.loop.filter.filter

        def filter_spy(pose, dt):
            out = f_filter(pose, dt)
            self._stage = {"play": _f(pose.as_array()), "filt": _f(out.as_array())}
            return out

        self.loop.filter.filter = filter_spy
        self.events: list[dict] = []
        self._plan = None

    # --- 궤적 채택 훅: ChunkTrack -> TrackPlan ---------------------------
    def _on_track(self, track, now_ns, skipped) -> None:
        loop = self.loop
        pol = loop.policies.get(track.policy_id)
        self._plan = {
            "seq_id": int(track.seq_id),
            "snap_id": int(track.snap_id),
            "policy_id": int(track.policy_id),
            "epoch": int(loop.mode.epoch),
            "t_obs": int(track.t_obs_ns),
            "t_recv": int(track.t_recv_ns),
            "anchor_time": int(track.anchor_time_ns),
            "dt": int(track.dt_ns),
            "switch_time": int(loop.player.pending[1]),
            "n": int(track.n),
            "pos": _f(track.pos),
            "quat": _f(track.quat),
            "ang": _f(track._ang[: track.n]),
            "eef": [int(x) for x in track.eef],
            "blend_mode": BLEND_MODE[loop.blender.mode],
            "tau": float(loop.blender.tau_s),
            "max_corr_speed": float(loop.blender.max_corr_speed),
            "max_corr_ang_speed": float(loop.blender.max_corr_ang_speed),
            "safe_eef": int(pol.safe_eef),
        }

    def _out(self) -> dict:
        loop = self.loop
        pose, eef = self.hal.sent[-1]
        b = loop.blender.state
        return {
            "target": pose,
            "eef": eef,
            "mode": int(loop.mode.mode),
            "epoch": int(loop.mode.epoch),
            "play_t": int(loop.player.play_t_ns),
            "rate": float(loop.rate_scaler.rate),
            "e_p": _f(b.e_p), "de_p": _f(b.de_p), "e_w": _f(b.e_w), "de_w": _f(b.de_w),
            "clamped": int(loop.limiter.n_clamped),
            "n_switch": int(loop.player.n_switch),
            **self._stage,
        }

    # --- 시나리오가 부르는 것 ---------------------------------------------
    def setup(self, now_ns: int) -> None:
        self.hal.reads.clear()
        self.loop.setup(now_ns)
        self.events.append({"ev": "config", **self.config()})
        self.events.append({"ev": "setup", "t": now_ns, "reads": list(self.hal.reads)})

    def tick(self, now_ns: int) -> None:
        self.hal.reads.clear()
        self._plan = None
        self._stage = {}
        self.loop.tick(now_ns)
        self.events.append({
            "ev": "tick",
            "t": now_ns,
            "reads": list(self.hal.reads),
            "jitter": float(self.loop.latency.jitter_ms),
            "plan": self._plan,
            "out": self._out(),
        })

    def resume(self, now_ns: int) -> bool:
        self.hal.reads.clear()
        ok = self.loop.resume(now_ns)
        self.events.append({"ev": "resume", "t": now_ns, "reads": list(self.hal.reads), "ret": bool(ok)})
        return ok

    def config(self) -> dict:
        """capabilities 반영이 끝난 뒤의 '실제로 쓰이는' 설정."""
        loop = self.loop
        c = loop.cfg
        adm = loop.admittance.p
        base = loop.policies.get(c.default_policy_id)
        return {
            "period_ns": int(c.period_ns),
            "mode": {k: float(getattr(c.mode, k)) for k in ("t_low_s", "t_hold_timeout_s", "resume_rate", "t_exhausted_s")},
            "rate": {
                "ramp_up_s": float(loop.rate_scaler.ramp_up_s),
                "ramp_down_s": float(loop.rate_scaler.ramp_down_s),
                "t_low_s": float(loop.rate_scaler.t_low_s),
                "t_exhausted_s": float(loop.rate_scaler.t_exhausted_s),
            },
            "filter_enabled": bool(c.filter_enabled),
            "filter": {
                "min_cutoff_pos": float(loop.filter.pos.min_cutoff), "beta_pos": float(loop.filter.pos.beta),
                "min_cutoff_rot": float(loop.filter.rot.min_cutoff), "beta_rot": float(loop.filter.rot.beta),
                "d_cutoff": float(loop.filter.pos.d_cutoff),
            },
            "admittance": {
                "enabled": bool(adm.enabled), "M": _f(adm.M), "D": _f(adm.D), "K": _f(adm.K),
                "deadband": _f(adm.deadband), "max_offset_p": float(adm.max_offset_p),
                "max_offset_w": float(adm.max_offset_w),
            },
            "limiter": {k: float(getattr(loop.limiter, k)) for k in ("v_max", "a_max", "w_max", "alpha_max")},
            "hal_fault_after": int(c.hal_fault_after),
            "hal_stale_after_ms": float(c.hal_stale_after_ms),
            "blend_mode": BLEND_MODE[loop.blender.mode],
            "blend_tau": float(loop.blender.tau_s),
            "max_corr_speed": float(loop.blender.max_corr_speed),
            "max_corr_ang_speed": float(loop.blender.max_corr_ang_speed),
            "safe_eef": int(base.safe_eef),
        }

    def summary(self) -> str:
        ticks = [e for e in self.events if e["ev"] == "tick"]
        modes = sorted({e["out"]["mode"] for e in ticks})
        n_plan = sum(1 for e in ticks if e["plan"])
        return (f"ticks={len(ticks)} plans={n_plan} modes={[ControlMode(m).name for m in modes]} "
                f"clamped={ticks[-1]['out']['clamped']} resumes={sum(1 for e in self.events if e['ev'] == 'resume')}")


# ----------------------------------------------------------------------
class AiFeeder:
    """run_sim.py 와 같은 방식의 가짜 AI 구동: 추론은 한 번에 하나, 30 Hz 촬영."""

    def __init__(self, rec: Recorder, ai: FakeAiNode) -> None:
        self.rec, self.ai = rec, ai
        self.pending: list = []
        self.next_capture = 0
        self.t0 = None

    def step(self, now: int, enabled: bool = True) -> None:
        if self.t0 is None:
            self.t0 = now
        loop = self.rec.loop
        if enabled and now >= self.next_capture and not self.pending:
            snap = loop.registry.latest()
            if snap is not None:
                self.pending.append((now + self.ai.infer_delay_ns(), now, snap.snapshot))
            self.next_capture = now + 33 * MS
        while self.pending and self.pending[0][0] <= now:
            _, t_obs, snap = self.pending.pop(0)
            if self.ai.drop():
                continue
            loop.ingest.inject(self.ai.make_chunk(snap, t_obs, (now - self.t0) * 1e-9), t_recv_ns=now)


def _line_ai(seed=0, **kw) -> FakeAiNode:
    planner = LinePlanner(start=np.zeros(3), direction=np.array([1.0, 0.0, 0.0]), speed=0.03,
                          amp=kw.pop("amp", 0.0), wavelength=0.25, align_yaw=kw.pop("align_yaw", False))
    return FakeAiNode(planner, seed=seed, **kw)


# ----------------------------------------------------------------------
# 시나리오
# ----------------------------------------------------------------------
def sc_user_example() -> Recorder:
    """사용자 예시: x +5 cm 진행 중 x=3 cm 에서 촬영, 100 ms 뒤 'y +3 cm' 도착 -> (3,3) 수렴."""
    rec = Recorder(SimHal(Pose(np.zeros(3)), SimParams(delay_ms=5.0, tau_s=0.02)))
    clock = SimClock()
    now = clock.start()
    rec.setup(now)

    def chunk(seq, axis, per_step, t_obs):
        steps = np.zeros((10, 6))
        steps[:, axis] = per_step
        return ActionChunk(seq_id=seq, t_obs_ns=t_obs, anchor_mode=AnchorMode.OBS_POSE, policy_id=1,
                           dt_ns=50 * MS, steps=steps, eef=np.ones(10, dtype=np.uint8))

    rec.loop.ingest.inject(chunk(1, 0, 0.005, now), t_recv_ns=now)
    t_obs = arrive = None
    for _ in range(1500):
        now = clock.wait_next()
        if t_obs is None and rec.loop.player.cmd_pose is not None and rec.loop.player.cmd_pose.p[0] >= 0.03:
            t_obs, arrive = now, now + 100 * MS
        if arrive is not None and now == arrive:
            rec.loop.ingest.inject(chunk(2, 1, 0.003, t_obs), t_recv_ns=now)
        rec.tick(now)
    return rec


def sc_curve_tracking() -> Recorder:
    """곡선 용접선 추종: 지연·지터·누락·측정 노이즈, yaw 정렬(회전 경로)까지."""
    start = Pose(np.array([0.0, 0.01, 0.0]))
    rec = Recorder(SimHal(start, SimParams(delay_ms=5.0, tau_s=0.02, noise_m=0.0002, seed=1)))
    feed = AiFeeder(rec, _line_ai(seed=1, amp=0.02, align_yaw=True, infer_ms=100.0, jitter_ms=30.0,
                                  dropout_p=0.05))
    clock = SimClock()
    now = clock.start()
    rec.setup(now)
    for _ in range(4000):
        now = clock.wait_next()
        feed.step(now)
        rec.tick(now)
    return rec


def sc_ai_stop_fault() -> Recorder:
    """AI 가 끊기면 DRAINING -> HOLDING -> (2 s) FAULT, 펌프 OFF."""
    rec = Recorder(SimHal(Pose(np.zeros(3)), SimParams(delay_ms=5.0, tau_s=0.02)))
    feed = AiFeeder(rec, _line_ai(seed=2, infer_ms=80.0, jitter_ms=10.0, dropout_p=0.0))
    clock = SimClock()
    now = clock.start()
    rec.setup(now)
    for i in range(3800):
        now = clock.wait_next()
        feed.step(now, enabled=i < 1000)
        rec.tick(now)
    return rec


class FlakyHal(SimHal):
    """ok=False / 측정 시각 정지 / 외력 펄스를 주입할 수 있는 시뮬 HAL. 힘 추정 있음."""

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.ok = True
        self.freeze = False
        self.force = np.zeros(6)
        self._frozen_t = 0

    def capabilities(self) -> RobotCapabilities:
        caps = super().capabilities()
        caps.supports_force = True
        return caps

    def read_state(self, now_ns: int) -> RobotState:
        s = super().read_state(now_ns)
        if not self.freeze:
            self._frozen_t = now_ns
        return RobotState(t_ns=self._frozen_t, pose=s.pose, wrench=self.force.copy(), ok=self.ok)


def sc_hal_fault_resume() -> Recorder:
    """HAL ok=False -> FAULT -> resume, 측정 시각 정지 -> FAULT -> resume. Admittance 켜짐."""
    hal = FlakyHal(Pose(np.zeros(3)), SimParams(delay_ms=5.0, tau_s=0.02))
    cfg = LoopConfig(default_policy_id=1, admittance=AdmittanceParams(enabled=True))
    rec = Recorder(hal, cfg)
    feed = AiFeeder(rec, _line_ai(seed=3, infer_ms=90.0, jitter_ms=20.0, dropout_p=0.0))
    clock = SimClock()
    now = clock.start()
    rec.setup(now)
    for i in range(4500):
        now = clock.wait_next()
        hal.force = np.array([0.0, 0.0, 6.0, 0.0, 0.0, 0.2]) if 400 <= i < 900 else np.zeros(6)
        hal.ok = not (1500 <= i < 1506)
        hal.freeze = 3000 <= i < 3080
        if i in (1800, 3300):
            rec.resume(now)
        feed.step(now)
        rec.tick(now)
    return rec


def sc_limiter_saturation() -> Recorder:
    """리미터 가속도 한계를 낮춰 자주 포화시킨다 -> sync_cmd 되먹임 경로."""
    cfg = LoopConfig(default_policy_id=1, limiter=dict(v_max=0.30, a_max=0.4, w_max=2.0, alpha_max=2.0))
    rec = Recorder(SimHal(Pose(np.array([0.0, 0.015, 0.0])), SimParams(delay_ms=5.0, tau_s=0.02)), cfg)
    feed = AiFeeder(rec, _line_ai(seed=4, amp=0.02, align_yaw=True, infer_ms=120.0, jitter_ms=40.0,
                                  dropout_p=0.1))
    clock = SimClock()
    now = clock.start()
    rec.setup(now)
    for _ in range(3000):
        now = clock.wait_next()
        feed.step(now)
        rec.tick(now)
    return rec


def sc_relative_restart() -> Recorder:
    """body_relative 정책(2): 건너뛰지 않고 현재 pose 에서 궤적 전체를 다시 시작."""
    rec = Recorder(SimHal(Pose(np.zeros(3)), SimParams(delay_ms=5.0, tau_s=0.02)))
    feed = AiFeeder(rec, _line_ai(seed=5, infer_ms=100.0, jitter_ms=30.0, dropout_p=0.05, policy_id=2))
    clock = SimClock()
    now = clock.start()
    rec.setup(now)
    for _ in range(3000):
        now = clock.wait_next()
        feed.step(now)
        rec.tick(now)
    return rec


SCENARIOS = {
    "user_example": sc_user_example,
    "curve_tracking": sc_curve_tracking,
    "ai_stop_fault": sc_ai_stop_fault,
    "hal_fault_resume": sc_hal_fault_resume,
    "limiter_saturation": sc_limiter_saturation,
    "relative_restart": sc_relative_restart,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--math", choices=["libm", "numpy"], default="libm",
                    help="libm: C++ 과 같은 수학 함수로 (기본), numpy: 원래 Python 그대로")
    args = ap.parse_args()
    if args.math == "libm":
        use_reference_math()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in SCENARIOS.items():
        if args.only and name != args.only:
            continue
        rec = fn()
        path = out / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for e in rec.events:
                f.write(json.dumps(e, separators=(",", ":")) + "\n")
        print(f"{name:20s} {rec.summary()}  -> {path}")


if __name__ == "__main__":
    main()
