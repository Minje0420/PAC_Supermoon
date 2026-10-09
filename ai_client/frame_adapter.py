"""제어 계층 pose 규약 <-> 모델 학습 규약 변환 (2026-10-09).

Piper 모델(실물 데이터셋 ddyyuu/piper-user-20261008-flange-2cam-v1, envs/piper_sim.py)은
  state  = Piper SDK 플랜지 pose (베이스 좌표, 실제 회전행렬의 rot6d)
  action = 플랜지 증분 [dp(베이스), dω(월드 왼쪽 곱)]
으로 학습됐다. 제어 계층(PAC_hal)은 **펜촉 TCP** pose로 주고받고, "그리기 자세 = 단위 쿼터니언"이 되도록 TCP
회전을 잡는다(PAC_hal hal/piper/piper_kinematic.urdf 의 gripper_base_to_tcp). 그래서 그대로 넣으면 state의
위치가 펜 길이(약 25cm)만큼, 회전이 통째로 달라진다.

변환 (월드 == Piper 베이스 가정, PAC_hal hal/config/piper.json base_frame="world"):
  플랜지 = TCP * inv(T_flange_tcp)
  T_flange_tcp = T_link6_tcp  (PAC_hal URDF gripper_base_to_tcp, gripper_base == link6)
  PAC_hal URDF(hal/piper/piper_kinematic.urdf)의 link6는 실물 SDK 플랜지와 같다 — 실물 데이터셋의 관절각으로 FK를
  계산하면 기록된 플랜지 pose와 평균 0.09mm, 최대 1.1mm, 회전 0.15° 이내(2026-10-09 확인). 그래서 추가 보정이 없다.
  (MuJoCo Menagerie 모델의 link6는 약 9mm 다르다 — 서버 시뮬 envs/piper_sim.py의 FLANGE_IN_LINK6가 그 보정. 여기엔 쓰지 않는다.)
모델 청크(플랜지 증분)는 플랜지 궤적으로 적분한 뒤 TCP 궤적으로 바꿔 다시 증분으로 만든다(회전이 거의 없으면
사실상 위치 증분 그대로).

PAC_hal에서 펜 장착(piper_pen_tcp.py)을 바꾸면 PIPER_HAL_TCP도 같이 바꿀 것.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

# PAC_hal hal/piper/piper_kinematic.urdf  <joint name="gripper_base_to_tcp">  (2026-10-09 기준)
PIPER_HAL_TCP_XYZ = np.array([0.0323523806378, 0.0, 0.256540728286])
PIPER_HAL_TCP_RPY = np.array([3.14159265359, -0.523598775598, 3.14159265359])
# 실험용: PAC_hal 펜 TCP 를 다른 그리기 자세로 다시 만들었다고 가정할 때 (예: 학습 데이터 자세에 맞춘 rpy)
#   PAC_TCP_RPY="r,p,y" 로 덮어쓴다. 실물에서는 PAC_hal piper_kinematic.urdf 값과 반드시 같아야 한다.
import os as _os  # noqa: E402

if _os.environ.get("PAC_TCP_RPY"):
    PIPER_HAL_TCP_RPY = np.array([float(v) for v in _os.environ["PAC_TCP_RPY"].split(",")])
FLANGE_IN_LINK6 = np.zeros(3)  # PAC_hal URDF link6 == SDK 플랜지 (위 설명)


def _T(p: np.ndarray, Rm: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rm, p
    return T


def _pose7_to_T(pose7: np.ndarray) -> np.ndarray:
    p = np.asarray(pose7, dtype=float)
    return _T(p[:3], R.from_quat(p[3:7]).as_matrix())


class PiperTcpToFlange:
    """제어 계층 TCP pose7 [xyz, qx qy qz qw] <-> 모델 플랜지 규약."""

    def __init__(self, tcp_xyz=PIPER_HAL_TCP_XYZ, tcp_rpy=PIPER_HAL_TCP_RPY, flange_in_link6=FLANGE_IN_LINK6):
        T_link6_tcp = _T(np.asarray(tcp_xyz, float), R.from_euler("xyz", tcp_rpy).as_matrix())  # URDF rpy = 고정축 xyz
        T_link6_flange = _T(np.asarray(flange_in_link6, float), np.eye(3))
        self.T_flange_tcp = np.linalg.inv(T_link6_flange) @ T_link6_tcp
        self.T_tcp_flange = np.linalg.inv(self.T_flange_tcp)

    def flange_T(self, tcp_pose7: np.ndarray) -> np.ndarray:
        return _pose7_to_T(tcp_pose7) @ self.T_tcp_flange

    def state9(self, tcp_pose7: np.ndarray) -> np.ndarray:
        """모델 observation.state = 플랜지 [xyz, R[:,0], R[:,1]]."""
        F = self.flange_T(tcp_pose7)
        return np.concatenate([F[:3, 3], F[:3, 0], F[:3, 1]]).astype(np.float32)

    def chunk_to_tcp(self, model_chunk: np.ndarray, tcp_pose7: np.ndarray) -> np.ndarray:
        """모델 청크 (T,7) 플랜지 증분 -> 같은 움직임의 TCP 증분 (T,7). 7번째(트리거)는 그대로."""
        m = np.asarray(model_chunk, dtype=float)
        F = self.flange_T(tcp_pose7)
        p, Rm = F[:3, 3].copy(), F[:3, :3].copy()
        tcp_prev = F @ self.T_flange_tcp
        out = m.copy()
        for k in range(len(m)):
            p = p + m[k, :3]
            Rm = R.from_rotvec(m[k, 3:6]).as_matrix() @ Rm
            tcp = _T(p, Rm) @ self.T_flange_tcp
            out[k, :3] = tcp[:3, 3] - tcp_prev[:3, 3]
            out[k, 3:6] = R.from_matrix(tcp[:3, :3] @ tcp_prev[:3, :3].T).as_rotvec()
            tcp_prev = tcp
        return out
