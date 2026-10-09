"""Piper 시뮬 HAL — 제어 계층(HalClient)에 실물 대신 붙는 MuJoCo Piper 부스.

C++ PiperHal(hal/cpp)과 같은 규약으로 동작한다:
  - send_target(world TCP pose, eef) -> yaw_only (그리기 자세 + yaw) -> IK -> 관절 스텝 제한(max_joint_speed)
  - read_state -> FK -> 측정 TCP pose. I/O 스레드가 control_period_ns(5ms) 주기로 돈다 (최신값 슬롯)
  - 기동 시 ready_point(그리기 자세)로 이동
  - eef=1 -> 그리퍼를 쥐고 펜촉에서 필라멘트(비드)가 나온다
여기에 더해 손목/고정 카메라를 30Hz로 렌더해 ZeroMQ로 흘려보낸다(ai_client ai_node --camera zmq 가 받는다).
종료할 때 펜촉 궤적과 비드로 선 따라 그리기를 채점한다(progress / coverage / 선까지 거리).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "control"))
sys.path.insert(0, str(ROOT))

from control_layer.geometry.se3 import Pose  # noqa: E402
from control_layer.hal_client.base import HalClient, RobotCapabilities, RobotState  # noqa: E402

from sim.piper_booth import CAMERA_HW, MIN_TIP_ABOVE_PAPER, Booth, PiperKinematics, build_model  # noqa: E402

BEAD_RADIUS = 0.0018
GRAVITY = 9.8


class PiperSimHal(HalClient):
    def __init__(self, booth: Booth, caps_json: Path, publish_cameras: bool = True,
                 cam_endpoints: dict[str, str] | None = None, camera_hz: float = 30.0,
                 bead_rgba=(0.95, 0.45, 0.08, 0.95), score_out: Path | None = None) -> None:
        self.booth = booth
        self.caps_dict = json.loads(Path(caps_json).read_text(encoding="utf-8"))
        self._caps = RobotCapabilities.from_dict(self.caps_dict)
        self.model = build_model(booth)
        self.kin = PiperKinematics(self.model)
        self.period_s = self._caps.control_period_ns * 1e-9
        self.max_joint_speed = float(self.caps_dict.get("max_joint_speed", 2.0))
        self.publish_cameras = publish_cameras
        self.cam_endpoints = cam_endpoints or {"wrist": "ipc:///tmp/pac_cam_wrist", "overview": "ipc:///tmp/pac_cam_overview"}
        self.camera_hz = camera_hz
        self.bead_rgba = np.asarray(bead_rgba, dtype=np.float32)
        self.score_out = score_out

        self._lock = threading.Lock()
        self._target: tuple[np.ndarray, np.ndarray, int] | None = None
        self._state = RobotState()
        self._qpos = self.kin.d.qpos.copy()
        self._beads: list[list[float]] = []  # [x, y, z, vz]
        self._tips: list[np.ndarray] = []
        self._eefs: list[int] = []
        self._run = threading.Event()
        self._threads: list[threading.Thread] = []
        self.io_errors = 0

    # ---------------------------------------------------------------- HalClient
    def capabilities(self) -> RobotCapabilities:
        return self._caps

    def read_state(self, now_ns: int) -> RobotState:
        return self._state  # I/O 스레드가 통째로 바꿔 끼운다 (원자적 참조 교체)

    def send_target(self, now_ns: int, pose: Pose, eef: int) -> None:
        self._target = (np.asarray(pose.p, float).copy(), np.asarray(pose.q, float).copy(), int(eef))

    # ---------------------------------------------------------------- 수명
    def start(self) -> None:
        ready = np.asarray(self.caps_dict.get("ready_point", [0.30, 0.0, 0.02]), dtype=float)
        if not self.kin.solve_tcp(ready, np.eye(3), iters=400):
            raise RuntimeError("준비 자세 IK 실패")
        self._publish_state(ok=True)
        self._run.set()
        self._threads = [threading.Thread(target=self._io_loop, daemon=True, name="sim-hal-io")]
        if self.publish_cameras:
            self._threads.append(threading.Thread(target=self._camera_loop, daemon=True, name="sim-hal-cam"))
        for t in self._threads:
            t.start()

    def close(self) -> None:
        self._run.clear()
        for t in self._threads:
            t.join(timeout=2.0)
        score = self.score()
        if score:
            print("[sim-hal] 채점:", json.dumps(score, ensure_ascii=False), flush=True)
            if self.score_out:
                Path(self.score_out).write_text(json.dumps(score, indent=2, ensure_ascii=False))

    # ---------------------------------------------------------------- I/O 스레드 (= C++ ArmHal 의 io_loop)
    def _publish_state(self, ok: bool, note: str = "") -> None:
        p, R = self.kin.tcp_pose()
        q = Rotation.from_matrix(R).as_quat()  # (x, y, z, w)
        self._state = RobotState(t_ns=time.monotonic_ns(), pose=Pose(p, q), ok=ok, note=note)
        with self._lock:
            self._qpos = self.kin.d.qpos.copy()

    def _io_loop(self) -> None:
        next_t = time.monotonic()
        last = time.monotonic()
        while self._run.is_set():
            now = time.monotonic()
            dt = min(max(now - last, self.period_s), 5 * self.period_s)
            last = now
            tgt = self._target
            ok, note = True, ""
            eef = 0
            if tgt is not None:
                p, q, eef = tgt
                yaw = Rotation.from_quat(q).as_euler("ZYX")[0]  # yaw_only: 기울기는 버린다 (HAL 과 같음)
                R = Rotation.from_euler("z", yaw).as_matrix()
                p = p.copy()
                p[2] = max(p[2], self.booth.paper_z + MIN_TIP_ABOVE_PAPER)
                q_prev = self.kin.d.qpos[self.kin.qadr].copy()
                if not self.kin.solve_tcp(p, R):
                    ok, note = False, "ik_unreachable"
                    self.kin.d.qpos[self.kin.qadr] = q_prev
                else:
                    step = self.kin.d.qpos[self.kin.qadr] - q_prev
                    worst = float(np.abs(step).max())
                    max_step = self.max_joint_speed * dt
                    if worst > max_step:  # 관절 스텝 제한 (C++ HAL 과 같은 안전망)
                        self.kin.d.qpos[self.kin.qadr] = q_prev + step * (max_step / worst)
                        ok, note = False, "joint_step_limit"
                        eef = 0
                mujoco.mj_kinematics(self.model, self.kin.d)
            if not ok:
                self.io_errors += 1
            closed = float(self.caps_dict.get("gripper_closed_m", 0.0)) / 2
            opened = float(self.caps_dict.get("gripper_open_m", 0.07)) / 2
            self.kin.set_gripper(closed if eef else opened)
            self._step_beads(eef, dt)
            self._publish_state(ok, note)
            next_t += self.period_s
            time.sleep(max(0.0, next_t - time.monotonic()))

    def _step_beads(self, eef: int, dt: float) -> None:
        tip = self.kin.tcp_pose()[0]
        self._tips.append(tip)
        self._eefs.append(eef)
        floor = self.booth.paper_z + BEAD_RADIUS
        with self._lock:
            if eef and (not self._beads or np.linalg.norm(np.asarray(self._beads[-1][:2]) - tip[:2]) > 0.0008):
                self._beads.append([tip[0], tip[1], tip[2], 0.0])
            for b in self._beads:
                if b[2] > floor:
                    b[3] -= GRAVITY * dt
                    b[2] = max(floor, b[2] + b[3] * dt)

    # ---------------------------------------------------------------- 카메라 스레드
    def _camera_loop(self) -> None:
        import zmq

        ctx = zmq.Context.instance()
        socks = {}
        for name, ep in self.cam_endpoints.items():
            s = ctx.socket(zmq.PUB)
            s.setsockopt(zmq.SNDHWM, 2)
            s.setsockopt(zmq.LINGER, 0)
            s.bind(ep)
            socks[name] = s
        data = mujoco.MjData(self.model)
        renderer = mujoco.Renderer(self.model, height=CAMERA_HW[0], width=CAMERA_HW[1])
        period = 1.0 / self.camera_hz
        next_t = time.monotonic()
        try:
            while self._run.is_set():
                with self._lock:
                    data.qpos[:] = self._qpos
                    beads = [b[:3] for b in self._beads]
                mujoco.mj_kinematics(self.model, data)
                mujoco.mj_camlight(self.model, data)
                t_ns = time.monotonic_ns()
                for name, s in socks.items():
                    renderer.update_scene(data, camera=name)
                    sc = renderer.scene
                    for b in beads:
                        if sc.ngeom >= sc.maxgeom:
                            break
                        mujoco.mjv_initGeom(sc.geoms[sc.ngeom], type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                            size=np.array([BEAD_RADIUS, 0, 0]), pos=np.asarray(b), mat=np.eye(3).ravel(),
                                            rgba=self.bead_rgba)
                        sc.ngeom += 1
                    img = renderer.render()
                    head = json.dumps({"t_ns": t_ns, "h": img.shape[0], "w": img.shape[1]}).encode()
                    s.send_multipart([head, np.ascontiguousarray(img).tobytes()], copy=False)
                next_t += period
                time.sleep(max(0.0, next_t - time.monotonic()))
        finally:
            renderer.close()
            for s in socks.values():
                s.close(0)

    # ---------------------------------------------------------------- 채점
    def score(self) -> dict:
        if not self._tips:
            return {}
        xy, paint = self.booth.seam_path_world()
        tips = np.array(self._tips)
        low = tips[:, 2] < self.booth.paper_z + 0.02
        d = np.linalg.norm(tips[:, None, :2] - xy[None], axis=2)
        near_i, near_d = d.argmin(1), d.min(1)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
        reach = low & (near_d < 0.005)
        out = {
            "scene": f"{self.booth.scene}:{self.booth.variant}",
            "progress": float(s[near_i[reach]].max() / s[-1]) if reach.any() else 0.0,
            "track_mm_when_low": float(near_d[low].mean() * 1000) if low.any() else None,
            "tip_min_above_paper_mm": float((tips[:, 2].min() - self.booth.paper_z) * 1000),
            "eef_on_frac": float(np.mean(self._eefs)),
            "hal_io_errors": self.io_errors,
        }
        beads = np.array([b[:2] for b in self._beads]) if self._beads else np.zeros((0, 2))
        if len(beads):
            probe = xy[paint][::4]
            dpb = np.linalg.norm(probe[:, None] - beads[None], axis=2).min(1)
            out["cov5"] = float(np.mean(dpb < 0.005))
            dbp = np.linalg.norm(beads[:, None] - xy[None], axis=2).min(1)
            out["off_bead_frac"] = float(np.mean(dbp > 0.003))
        return out
