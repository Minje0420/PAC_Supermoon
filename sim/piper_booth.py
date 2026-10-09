"""Piper 부스 MuJoCo 모델 — 클라이언트 시뮬 HAL(piper_sim_hal.py)이 쓴다.

pac2026-server ai_layer/envs/piper_sim.py(학습 데이터 생성용)와 같은 부스(흰 상자, 반사 바닥, 고정 카메라 보정값,
손목 카메라, 3D 펜)를 만들되, **로봇 기구학과 좌표는 HAL과 똑같이** 맞춘다:
  - 로봇: hal/piper/piper.urdf (HAL 정본 URDF, 메시 포함). 이 URDF의 link6 = 실물 SDK 플랜지 (frame_adapter.py 설명)
  - 펜촉 TCP: hal/piper/piper_kinematic.urdf gripper_base_to_tcp (ai_client/frame_adapter.py PIPER_HAL_TCP_*)
  - 월드 = Piper 베이스, 종이 면 z = hal/config/piper.json paper_z (받침 0.8cm -> -0.008)
  - 자세 규약: TCP 쿼터니언 (0,0,0,1) = 그리기 자세, yaw_only (HAL과 같음)
그래서 이 시뮬에서 제어 계층·AI 노드가 보는 pose/명령은 실물 HAL과 같은 의미다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "hal" / "piper" / "piper.urdf"
TEXTURES = Path(__file__).resolve().parent / "assets" / "textures"
CAMERA_HW = (240, 320)

import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from ai_client.frame_adapter import PIPER_HAL_TCP_RPY, PIPER_HAL_TCP_XYZ  # noqa: E402

T_LINK6_TCP = np.eye(4)
T_LINK6_TCP[:3, :3] = Rotation.from_euler("xyz", PIPER_HAL_TCP_RPY).as_matrix()
T_LINK6_TCP[:3, 3] = PIPER_HAL_TCP_XYZ
T_TCP_LINK6 = np.linalg.inv(T_LINK6_TCP)

# 펜 모양(시각용): 실물 고정 카메라 영상에서 맞춘 펜 축 방향 (server envs/piper_sim.py PEN_DIR_FLANGE)
PEN_DIR_LINK6 = np.array([0.121, -0.069, 0.990]) / np.linalg.norm([0.121, -0.069, 0.990])
PEN_LED_LINK6 = np.array([0.021, 0.016, 0.145])

# 카메라 (server envs/piper_sim.py 와 같은 보정값)
OVERVIEW_POS = np.array([0.14, 0.365, 0.108])
OVERVIEW_FWD = np.array([0.56, -0.80, -0.20])
OVERVIEW_FOVY = 43.0
# 손목 카메라: 실물 시연 자세(플랜지 14.5° 기울기)에서의 월드 기준 오프셋 — link6 좌표로 바꿔 붙인다
_R_DATA = Rotation.from_euler("zy", [0.0, -14.5], degrees=True).as_matrix() @ np.diag([-1.0, 1.0, -1.0])
WRIST_POS_LINK6 = _R_DATA.T @ np.array([0.10, 0.0, 0.02])
WRIST_FWD_LINK6 = _R_DATA.T @ np.array([0.04, 0.0, -1.0])
WRIST_UP_LINK6 = _R_DATA.T @ np.array([1.0, 0.0, 0.0])
WRIST_FOVY = 58.0

BOOTH_X = (-0.02, 0.62)
BOOTH_Y = (-0.40, 0.40)
BOOTH_H = 0.55
SO101_PAPER_CENTER = np.array([0.25, 0.0])  # GT json(mm) 좌표가 기준으로 삼은 원래 용지 중심
PAPER_HALF = (0.1485, 0.105)
MIN_TIP_ABOVE_PAPER = 0.001  # 펜촉이 종이 아래로 파고들지 않게


def _look_quat(fwd: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = fwd / np.linalg.norm(fwd)
    right = np.cross(f, up)
    right /= np.linalg.norm(right)
    up_c = np.cross(right, f)
    x, y, z, w = Rotation.from_matrix(np.stack([right, up_c, -f], axis=1)).as_quat()
    return np.array([w, x, y, z])


@dataclass
class Booth:
    scene: str = "straight"
    variant: int = 0
    paper_center: np.ndarray = field(default_factory=lambda: np.array([0.35, 0.0]))
    paper_yaw_deg: float = -90.0  # A4 긴 변이 로봇 기준 좌우(y)로
    paper_z: float = -0.008
    overview_pos: np.ndarray = field(default_factory=lambda: OVERVIEW_POS.copy())
    overview_fwd: np.ndarray = field(default_factory=lambda: OVERVIEW_FWD.copy())
    light: float = 0.45
    floor_rgb: tuple = (0.76, 0.77, 0.78)
    wall_rgb: tuple = (0.80, 0.80, 0.79)
    paper_gray: float = 0.85
    reflectance: float = 0.25

    @staticmethod
    def from_seed(scene: str, variant: int, paper_z: float, seed: int | None) -> "Booth":
        b = Booth(scene=scene, variant=variant, paper_z=paper_z)
        if seed is None:
            return b
        rng = np.random.default_rng(seed)
        b.paper_center = b.paper_center + rng.uniform([-0.02, -0.03], [0.02, 0.03])
        b.paper_yaw_deg += rng.uniform(-8, 8)
        b.overview_pos = b.overview_pos + rng.uniform([-0.03, -0.02, -0.01], [0.03, 0.02, 0.01])
        b.overview_fwd = Rotation.from_euler("z", rng.uniform(-6, 6), degrees=True).as_matrix() @ b.overview_fwd
        g = rng.uniform(0.70, 0.84)
        b.floor_rgb = (g, g, g + 0.01)
        b.wall_rgb = (g + 0.04,) * 3
        b.paper_gray = min(1.0, g + 0.08)
        b.light = rng.uniform(0.35, 0.6)
        return b

    def texture_png(self) -> Path:
        name = self.scene if self.variant == 0 else f"{self.scene}_{self.variant}"
        return TEXTURES / f"a4_weld_seam_{name}.png"

    def seam_path_world(self, spacing: float = 0.0005) -> tuple[np.ndarray, np.ndarray]:
        """정답 선 (M,2) 월드 xy + 칠해야 하는 점 (M,) — 점선은 끊긴 구간이 False. 채점용."""
        name = self.scene if self.variant == 0 else f"{self.scene}_{self.variant}"
        d = json.loads((TEXTURES / f"a4_weld_seam_{name}.json").read_text())
        mm = np.asarray(d["path_mm"], dtype=float)
        local = np.stack([-PAPER_HALF[0] + mm[:, 0] * 1e-3, PAPER_HALF[1] - mm[:, 1] * 1e-3], axis=1)
        seg = np.linalg.norm(np.diff(local, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        t = np.arange(0.0, s[-1], spacing)
        local = np.stack([np.interp(t, s, local[:, k]) for k in range(2)], axis=1)
        a = np.deg2rad(self.paper_yaw_deg)
        Rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        xy = local @ Rz.T + self.paper_center
        dash = d.get("dash_mm")
        paint = np.ones(len(xy), bool) if dash is None else np.mod(t, (dash[0] + dash[1]) * 1e-3) < dash[0] * 1e-3
        return xy, paint


def build_model(booth: Booth) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(URDF))
    # URDF 로 읽으면 discardvisual 이 켜져 있어 충돌 없는(시각용) geom 을 컴파일 때 전부 버린다 — 끈다
    spec.compiler.discardvisual = False
    spec.visual.headlight.diffuse = [booth.light] * 3
    spec.visual.headlight.ambient = [0.35] * 3
    spec.visual.headlight.specular = [0.0] * 3
    for g in spec.geoms:  # URDF 충돌 지오메트리는 쓰지 않는다 (운동학 시뮬)
        g.contype = 0
        g.conaffinity = 0

    tex = spec.add_texture(name="seam", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(booth.texture_png()))
    paper = spec.add_material(name="paper", rgba=[booth.paper_gray] * 3 + [1], specular=0.1, shininess=0.3,
                              reflectance=booth.reflectance)
    paper.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    spec.add_material(name="booth_floor", rgba=[*booth.floor_rgb, 1], specular=0.3, shininess=0.6,
                      reflectance=booth.reflectance)
    spec.add_material(name="booth_wall", rgba=[*booth.wall_rgb, 1], specular=0.05, shininess=0.1)

    wb = spec.worldbody
    z0 = booth.paper_z - 0.0005
    cx, cy = (BOOTH_X[0] + BOOTH_X[1]) / 2, (BOOTH_Y[0] + BOOTH_Y[1]) / 2
    hx, hy = (BOOTH_X[1] - BOOTH_X[0]) / 2, (BOOTH_Y[1] - BOOTH_Y[0]) / 2
    nc = dict(contype=0, conaffinity=0)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[hx + 0.3, hy + 0.3, 0.01], pos=[cx, cy, z0],
                material="booth_floor", **nc)
    for name, pos, size in [
        ("wall_back", [BOOTH_X[1], cy, z0 + BOOTH_H / 2], [0.005, hy, BOOTH_H / 2]),
        ("wall_left", [cx, BOOTH_Y[1], z0 + BOOTH_H / 2], [hx, 0.005, BOOTH_H / 2]),
        ("wall_right", [cx, BOOTH_Y[0], z0 + BOOTH_H / 2], [hx, 0.005, BOOTH_H / 2]),
        ("ceiling", [cx, cy, z0 + BOOTH_H], [hx, hy, 0.005]),
    ]:
        wb.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, material="booth_wall", **nc)
    wb.add_light(name="booth_light", pos=[cx, cy, z0 + BOOTH_H - 0.02], dir=[0, 0, -1],
                 diffuse=[booth.light * 0.6] * 3, specular=[0.1] * 3, castshadow=0, cutoff=80, exponent=1)
    a = np.deg2rad(booth.paper_yaw_deg)
    wb.add_geom(name="a4_paper", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[*PAPER_HALF, 0.001],
                pos=[*booth.paper_center, booth.paper_z], quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)], material="paper", **nc)
    wb.add_camera(name="overview", pos=booth.overview_pos, quat=_look_quat(booth.overview_fwd, np.array([0, 0, 1.0])),
                  fovy=OVERVIEW_FOVY)

    link6 = spec.body("link6")
    link6.add_site(name="flange", pos=[0, 0, 0], size=[0.003, 0, 0], rgba=[1, 0, 0, 0], group=4)
    tip = T_LINK6_TCP[:3, 3]
    d = PEN_DIR_LINK6
    top, body_end = tip - 0.17 * d, tip - 0.014 * d
    pen = dict(contype=0, conaffinity=0, group=1)
    link6.add_geom(name="pen_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[*top, *body_end], size=[0.0095, 0, 0],
                   rgba=[0.25, 0.78, 0.8, 1], **pen)
    link6.add_geom(name="pen_nozzle", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*body_end, *(tip - 0.002 * d)],
                   size=[0.0035, 0, 0], rgba=[0.12, 0.12, 0.13, 1], **pen)
    link6.add_geom(name="pen_led", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.003, 0, 0], pos=PEN_LED_LINK6,
                   rgba=[0.3, 1.0, 0.4, 1], **pen)
    link6.add_site(name="tcp", pos=tip, quat=Rotation.from_matrix(T_LINK6_TCP[:3, :3]).as_quat()[[3, 0, 1, 2]],
                   size=[0.002, 0, 0], rgba=[1, 0, 0, 0], group=4)
    link6.add_camera(name="wrist", pos=WRIST_POS_LINK6, quat=_look_quat(WRIST_FWD_LINK6, WRIST_UP_LINK6), fovy=WRIST_FOVY)

    model = spec.compile()
    # 실물: 팔 링크는 흰/회색, 그리퍼(gripper_base, link7, link8)는 검정
    grip = {model.body(n).id for n in ("link6", "link7", "link8")}
    pen_ids = {model.geom(n).id for n in ("pen_body", "pen_nozzle", "pen_led")}
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        if b == 0 or g in pen_ids or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        model.geom_rgba[g] = [0.07, 0.07, 0.08, 1] if b in grip else [0.88, 0.88, 0.9, 1]
    return model


class PiperKinematics:
    """HAL URDF 기구학 + 감쇠 최소제곱 IK (link6 = 플랜지). 렌더러 없음 — 스레드마다 따로 만든다."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.m = model
        self.d = mujoco.MjData(model)
        self.qadr = np.array([model.joint(f"joint{i}").qposadr[0] for i in range(1, 7)])
        self.dadr = np.array([model.joint(f"joint{i}").dofadr[0] for i in range(1, 7)])
        self.qrange = model.jnt_range[[model.joint(f"joint{i}").id for i in range(1, 7)]]
        self.site = model.site("flange").id
        self.tcp = model.site("tcp").id
        self.d.qpos[self.qadr] = [0.0, 1.5, -1.1, 0.0, 1.1, 0.0]  # 펜이 아래를 향하는 흔한 자세
        self.set_gripper(0.035)
        mujoco.mj_kinematics(model, self.d)

    def set_gripper(self, half_open_m: float) -> None:
        j7, j8 = self.m.joint("joint7"), self.m.joint("joint8")
        self.d.qpos[j7.qposadr[0]] = np.clip(half_open_m, *self.m.jnt_range[j7.id])
        self.d.qpos[j8.qposadr[0]] = np.clip(-half_open_m, *self.m.jnt_range[j8.id])

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.d.site_xpos[self.tcp].copy(), self.d.site_xmat[self.tcp].reshape(3, 3).copy()

    def solve_tcp(self, p_tcp: np.ndarray, R_tcp: np.ndarray, iters: int = 60) -> bool:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_tcp, p_tcp
        F = T @ T_TCP_LINK6
        pos, R = F[:3, 3], F[:3, :3]
        m, d = self.m, self.d
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            ep = pos - d.site_xpos[self.site]
            er = Rotation.from_matrix(R @ d.site_xmat[self.site].reshape(3, 3).T).as_rotvec()
            if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(er) < 1e-4:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self.site)
            J = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([ep, er]))
            d.qpos[self.qadr] = np.clip(d.qpos[self.qadr] + np.clip(dq, -0.3, 0.3), self.qrange[:, 0], self.qrange[:, 1])
        mujoco.mj_kinematics(m, d)
        return bool(np.linalg.norm(pos - d.site_xpos[self.site]) < 1e-3)
