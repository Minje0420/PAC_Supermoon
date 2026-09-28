"""IK 왕복 테스트 — 로봇 없이 민제님 IK(ik_solver_v7)가 맞게 푸는지 확인한다.

원리
    랜덤 관절값 q_true
      -> FK -> 목표 손끝 pose        (정답이 반드시 존재하는 목표)
      -> IK -> 관절값 q_sol
      -> FK -> 실제 손끝 pose
    목표 pose 와 실제 pose 가 거의 같으면 성공.

두 가지 상황을 따로 잰다
    warm : IK 시작값이 정답 근처 (HAL 에서 '직전 답'으로 시작하는 실제 상황)
    cold : IK 시작값이 항상 0 자세 (최악의 경우)

실행
    python tests/ik_roundtrip.py              # 기본 100번
    python tests/ik_roundtrip.py --n 500
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HAL_DIR / "so_arm"))
from ik_solver_v7 import DLSInverseKinematicsV7  # noqa: E402

URDF = HAL_DIR / "so_arm" / "so_arm_kinematic.urdf"
POS_OK_M = 1e-3                  # 위치 오차 합격선: 1 mm
ROT_OK_DEG = 1.0                 # roll/pitch 오차 합격선: 1 도


def random_joints(ik, rng, ratio=0.8):
    """안전 한계의 80% 안에서 랜덤 관절값"""
    q = []
    for name in ik.joint_names:
        lo, hi = ik.safe_limits[name]
        c, h = (lo + hi) / 2, (hi - lo) / 2 * ratio
        q.append(rng.uniform(c - h, c + h))
    return np.array(q)


def run(ik, rng, n, mode):
    pos_err, rot_err, ms, iters = [], [], [], []
    for _ in range(n):
        q_true = random_joints(ik, rng)
        T_goal = ik.forward_kinematics(q_true)

        if mode == "warm":       # 정답에서 관절마다 최대 ±3도 벗어난 곳에서 시작
            q0 = q_true + rng.uniform(-0.05, 0.05, size=q_true.shape)
        else:                    # 항상 0 자세에서 시작
            q0 = np.zeros_like(q_true)

        t = time.perf_counter()
        q_sol = ik.solve(T_goal[:3, 3], T_goal[:3, :3], q0)
        ms.append((time.perf_counter() - t) * 1e3)
        iters.append(ik.last_iterations)

        T_got = ik.forward_kinematics(q_sol)
        pos_err.append(np.linalg.norm(T_goal[:3, 3] - T_got[:3, 3]))
        rv = R.from_matrix(T_goal[:3, :3] @ T_got[:3, :3].T).as_rotvec()
        rot_err.append(np.degrees(np.linalg.norm(rv[:2])))   # roll/pitch 만 (yaw 는 자유)

    pos_err, rot_err, ms = map(np.array, (pos_err, rot_err, ms))
    ok = (pos_err < POS_OK_M) & (rot_err < ROT_OK_DEG)
    print(f"\n[{mode}] {n}회")
    print(f"  성공률          : {ok.mean():6.1%}   (위치 < 1 mm 그리고 roll/pitch < 1 도)")
    print(f"  위치 오차  mm   : 중간 {np.median(pos_err)*1e3:.3f}   95% {np.percentile(pos_err,95)*1e3:.3f}   최대 {pos_err.max()*1e3:.3f}")
    print(f"  자세 오차  도   : 중간 {np.median(rot_err):.3f}   95% {np.percentile(rot_err,95):.3f}   최대 {rot_err.max():.3f}")
    print(f"  IK 시간    ms   : 중간 {np.median(ms):.2f}   95% {np.percentile(ms,95):.2f}   최대 {ms.max():.2f}")
    print(f"  반복 횟수       : 중간 {int(np.median(iters))}   최대 {max(iters)}")
    return ok.mean(), float(np.percentile(ms, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ik = DLSInverseKinematicsV7(urdf_path=str(URDF))
    rng = np.random.default_rng(args.seed)
    print("=" * 60)
    print("IK 왕복 테스트 (로봇 없이)")
    print("=" * 60)
    warm_ok, warm_ms = run(ik, rng, args.n, "warm")
    cold_ok, _ = run(ik, rng, args.n, "cold")

    print("\n" + "=" * 60)
    print("판정")
    print(f"  warm 성공률 99% 이상 : {'통과' if warm_ok >= 0.99 else '실패'}  ({warm_ok:.1%})")
    print(f"  warm IK 95% 시간     : {warm_ms:.2f} ms  -> HAL 주기 안에 넉넉한지 확인")
    print("  cold 성공률은 참고용 (HAL 은 항상 직전 답에서 시작하므로)")


if __name__ == "__main__":
    main()
