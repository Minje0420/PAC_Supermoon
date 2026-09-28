"""yaw_only IK 검증 — 로봇 없이 돌아간다.

네 가지를 잰다.
    1. 툴 수직 아래 자세로 닿는 작업공간 (HAL caps json 의 workspace 값이 된다)
    2. yaw 를 따라갈 수 있는 범위 (wrist_roll 한계 때문에 무제한이 아니다)
    3. 용접선 따라가기 정확도 (실제 쓰임새)
    4. IK 한 번에 걸리는 시간 (HAL 주기 안에 들어가는지)

실행
    python tests/test_yaw_only_ik.py
    python tests/test_yaw_only_ik.py --plane -0.03   # 작업면 높이를 바꿔서
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HAL_DIR / "so_arm"))
from yaw_only_ik import YawOnlyIK, tool_down_quat  # noqa: E402

URDF = HAL_DIR / "so_arm" / "so_arm_kinematic.urdf"


def find_seed(ik, p, yaw=0.0, tries=30, rng=None):
    """좋은 시작점을 랜덤으로 찾는다 (기동 시 한 번만 하는 일)."""
    rng = rng or np.random.default_rng(0)
    best = None
    for _ in range(tries):
        q0 = rng.uniform(ik._lo, ik._hi)
        r = ik.solve(p, yaw, q0, max_iter=150)
        if best is None or (r.pos_err + r.rot_err) < (best.pos_err + best.rot_err):
            best = r
        if best.ok:
            break
    return best


# ----------------------------------------------------------------------
def test_workspace(ik, planes, rng):
    print("\n[1] 툴 수직 아래로 닿는 범위  (O = 닿음, . = 못 닿음)")
    print("     가로축 y = -0.16 ~ +0.16 m")
    best_plane, best_count = None, -1
    for z in planes:
        print(f"  --- 작업면 z = {z:+.2f} m (로봇 바닥면 기준) ---")
        count = 0
        for x in np.arange(0.12, 0.33, 0.04):
            row = ""
            for y in np.arange(-0.16, 0.17, 0.04):
                r = find_seed(ik, np.array([x, y, z]), 0.0, tries=8, rng=rng)
                row += "O" if r.ok else "."
                count += int(r.ok)
            print(f"    x={x:.2f} : {row}")
        if count > best_count:
            best_plane, best_count = z, count
    print(f"  -> 가장 넓은 작업면: z = {best_plane:+.2f} m")
    return best_plane


def test_yaw_range(ik, p, rng):
    print(f"\n[2] yaw 추종 범위  (기준점 {np.round(p, 3)})")
    seed = find_seed(ik, p, 0.0, tries=30, rng=rng)
    if not seed.ok:
        print("  기준점에 닿지 못함 — 건너뜀")
        return None
    good = []
    q_warm = seed.q.copy()
    for deg in range(-180, 181, 10):
        r = ik.solve(p, np.radians(deg), q_warm, max_iter=60)
        if r.ok:
            good.append(deg)
            q_warm = r.q
        else:
            q_warm = seed.q.copy()   # 실패하면 기준 자세에서 다시 시작
    if good:
        print(f"  성공한 yaw : {min(good):+d} 도 ~ {max(good):+d} 도  ({len(good)}/37 각도)")
        print("  범위 밖이면 wrist_roll 한계 -> IK 가 reason='yaw_out_of_range' 로 알린다")
    else:
        print("  성공한 yaw 없음")
    return good


def test_seam(ik, z, rng):
    print(f"\n[3] 용접선 따라가기  (x 0.15 -> 0.25 m, 1 mm 간격, z = {z:+.2f})")
    seed = find_seed(ik, np.array([0.15, 0.0, z]), 0.0, tries=30, rng=rng)
    if not seed.ok:
        print("  시작점에 닿지 못함 — 건너뜀")
        return
    q = seed.q.copy()
    pos_err, rot_err, ms, fails = [], [], [], 0
    for x in np.arange(0.15, 0.2501, 0.001):
        yaw = np.radians(10.0 * np.sin((x - 0.15) / 0.1 * 2 * np.pi))  # 살짝 흔들리는 용접선
        t0 = time.perf_counter()
        r = ik.solve(np.array([x, 0.0, z]), yaw, q)
        ms.append((time.perf_counter() - t0) * 1e3)
        q = r.q
        pos_err.append(r.pos_err)
        rot_err.append(r.rot_err)
        fails += int(not r.ok)
    pos_err, rot_err, ms = map(np.array, (pos_err, rot_err, ms))
    print(f"  점 {len(ms)}개 중 실패 {fails}개")
    print(f"  위치 오차 mm : 중간 {np.median(pos_err)*1e3:.3f}   최대 {pos_err.max()*1e3:.3f}")
    print(f"  자세 오차 도 : 중간 {np.degrees(np.median(rot_err)):.3f}   최대 {np.degrees(rot_err.max()):.3f}")
    print(f"  IK 시간   ms : 중간 {np.median(ms):.2f}   95% {np.percentile(ms,95):.2f}   최대 {ms.max():.2f}")
    return float(np.percentile(ms, 95))


def test_convention(ik, rng):
    print("\n[4] 자세 규약 확인")
    p = np.array([0.20, 0.0, -0.03])
    seed = find_seed(ik, p, 0.0, tries=30, rng=rng)
    if not seed.ok:
        print("  기준점에 닿지 못함 — 건너뜀")
        return
    d = ik.tool_direction(seed.q)
    print(f"  목표 쿼터니언 (0,0,0,1) 일 때 툴 방향 = {np.round(d, 3)}   (수직 아래면 [0 0 -1])")
    print(f"  단위 쿼터니언 tool_down_quat(0) = {np.round(tool_down_quat(0.0), 3)}")
    # 기울어진 목표를 줘도 yaw 만 뽑아 쓰는지
    r = ik.solve_pose(p, tool_down_quat(np.radians(30.0)), seed.q)
    print(f"  yaw 30도 목표 -> 위치오차 {r.pos_err*1e3:.3f} mm, 자세오차 {np.degrees(r.rot_err):.3f} 도, ok={r.ok}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plane", type=float, default=None, help="작업면 높이 하나만 볼 때 [m]")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    ik = YawOnlyIK(URDF)
    print("=" * 64)
    print("yaw_only IK 검증 (툴 수직 아래 + yaw 추종)")
    print("=" * 64)

    planes = [args.plane] if args.plane is not None else [0.02, 0.0, -0.03, -0.06]
    z = test_workspace(ik, planes, rng)
    test_yaw_range(ik, np.array([0.20, 0.0, z]), rng)
    p95 = test_seam(ik, z, rng)
    test_convention(ik, rng)

    print("\n" + "=" * 64)
    print("요약")
    print(f"  작업면 높이   : z = {z:+.2f} m  (로봇 바닥면보다 아래 = 받침 위에 올려야 함)")
    if p95:
        print(f"  IK 시간 (95%) : {p95:.2f} ms  -> C++ 로 옮기면 더 빨라진다")
    print("  HAL 은 ok=False 일 때 reason 을 RobotState.note 로 그대로 올린다")


if __name__ == "__main__":
    main()
