"""Piper 에 3D 펜을 단 TCP 를 계산해 계산 전용 URDF 와 C++ 모델 헤더를 다시 만든다.

펜 장착 (기본값)
    - 왼쪽 손가락(link8, gripper_base +y 쪽)에 펜을 단다. 손가락 끝 = gripper_base z 0.1358 m
    - 펜은 그리퍼 축과 거의 평행, 바닥 쪽으로 --pen-tilt-deg 만큼 기울어짐
    - 펜촉 = 손가락 끝에서 펜 방향으로 --pen-beyond-tip m
    - 그릴 때(그리퍼를 쥐어 펜이 나올 때) 펜촉은 두 손가락 사이 거의 중심 -> --pen-lateral 0.
      펜이 안 나올 때(그리퍼를 편 때)의 펜촉 위치는 상관없다

그리기 자세 = 쿼터니언 (0,0,0,1)
    그리퍼 축을 수평 전방(+x)에서 --grip-pitch-deg 만큼 아래로 숙이고, 손가락은 좌우(y)로 벌어지는 자세.
    TCP 회전을 이 자세에서 단위행렬이 되게 잡는다. 그래서 SO-arm 처럼 '단위 쿼터니언 + yaw' 로 명령한다.
    60 도가 펜 기울기 10~20 도 모두에서 종이 면(받침 0.8 cm) 작업공간이 가장 넓다 (hal/README.md 'Piper').

    python tools/piper_pen_tcp.py                       # 기본값으로 다시 생성
    python tools/piper_pen_tcp.py --pen-tilt-deg 12 --pen-beyond-tip 0.125
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HAL = Path(__file__).resolve().parents[1]
FINGER_TIP_Z = 0.1358  # gripper_base 에서 손가락 끝 (link7/link8 메시 끝 = 관절 원점)


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rpy_from_matrix(R: np.ndarray):
    # URDF: R = Rz(yaw) Ry(pitch) Rx(roll)
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pen-tilt-deg", type=float, default=15.0, help="펜이 그리퍼 축에서 바닥 쪽으로 기운 각도")
    ap.add_argument("--pen-beyond-tip", type=float, default=0.125, help="손가락 끝에서 펜촉까지 [m]")
    ap.add_argument("--pen-lateral", type=float, default=0.0, help="그릴 때(그리퍼를 쥔 상태) 펜촉의 옆 오프셋 [m], + = 왼쪽(link8). 쥐면 거의 중심이라 0")
    ap.add_argument("--grip-pitch-deg", type=float, default=60.0, help="그리기 자세에서 그리퍼를 숙이는 각도")
    ap.add_argument("--urdf", default=str(HAL / "piper/piper.urdf"))
    a = ap.parse_args()

    beta = np.deg2rad(a.pen_tilt_deg)
    alpha = np.deg2rad(a.grip_pitch_deg)
    # 그리퍼 수평 전방 자세의 gripper_base 축: z = 전방(+x), y = 왼쪽(+y), x = 아래(-z)
    # 펜 방향 (gripper_base 기준): z 축을 x(아래) 쪽으로 beta
    pen_dir = np.array([np.sin(beta), 0.0, np.cos(beta)])
    tcp_xyz = np.array([0.0, a.pen_lateral, FINGER_TIP_Z]) + a.pen_beyond_tip * pen_dir
    R_h = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)
    R_draw = rot_y(alpha) @ R_h  # 그리퍼를 alpha 만큼 아래로
    rpy = rpy_from_matrix(R_draw.T)  # 그리기 자세에서 TCP = 단위행렬
    world_pen = R_draw @ pen_dir
    print(f"TCP (gripper_base 기준) xyz = {np.round(tcp_xyz, 6)}, rpy = {np.round(rpy, 6)}")
    print(f"그리기 자세에서 펜 방향 (월드) = {np.round(world_pen, 3)}  -> 수평에서 "
          f"{np.degrees(np.arcsin(-world_pen[2])):.1f} 도 아래")

    py = sys.executable
    subprocess.run([py, str(HAL / "tools/make_kinematic_urdf.py"), a.urdf, str(HAL / "piper/piper_kinematic.urdf"),
                    "--tcp-parent", "gripper_base", "--tcp-xyz", *map(str, tcp_xyz), "--tcp-rpy", *map(str, rpy)],
                   check=True)
    subprocess.run([py, str(HAL / "tools/gen_cpp_model.py"), str(HAL / "piper/piper_kinematic.urdf"),
                    str(HAL / "cpp/piper_model.hpp"), "--namespace", "piper",
                    "--joints", "joint1,joint2,joint3,joint4,joint5,joint6"], check=True)
    print("다음: python tests/gen_golden_fk_piper.py && cd cpp && ./build.sh")


if __name__ == "__main__":
    main()
