"""전환 보간 알고리즘 데모.

    이전 명령: x 로 +5 cm  ->  x = 3 cm 에서 촬영(t_obs), 추론 시작
    추론 100 ms 동안 x = 4 cm 까지 진행
    새 명령: (x=3cm 기준) y 로 +3 cm

세 가지 처리 방식을 나란히 비교한다.
    offset_decay : 오프셋을 두고 0 으로 수렴  -> (3, 3) 으로 부드럽게
    shift        : 오프셋을 유지              -> (4, 3)
    hard         : 즉시 전환                  -> (3, 3) 이지만 순간 점프

실행:  ./.venv/bin/python tools/demo_scenario.py [--csv out.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from control_layer.geometry.se3 import Pose  # noqa: E402
from control_layer.protocol.messages import ActionChunk  # noqa: E402
from control_layer.trajectory.blender import OffsetBlender  # noqa: E402
from control_layer.trajectory.chunk_track import ChunkTrack  # noqa: E402
from control_layer.trajectory.player import SequencePlayer  # noqa: E402
from control_layer.trajectory.rate_scaler import RateScaler  # noqa: E402

DT_STEP = 50_000_000
DT_LOOP = 0.001
NSL = 1_000_000


def make_chunk(n, axis, per_step, seq_id=1):
    steps = np.zeros((n, 6))
    steps[:, axis] = per_step
    return ActionChunk(seq_id=seq_id, dt_ns=DT_STEP, steps=steps, eef=np.ones(n, dtype=np.uint8))


def run(mode: str, relative: bool = False):
    blender = OffsetBlender(tau_s=0.15, mode=mode, max_corr_speed=0.25)
    rate = RateScaler(t_low_s=0.15, ramp_up_s=0.001, ramp_down_s=0.05)
    rate.reset(1.0)
    player = SequencePlayer(blender, rate)
    player.hold_pose(Pose(np.zeros(3)))

    player.schedule(ChunkTrack(make_chunk(10, 0, 0.005), Pose(np.zeros(3)), 0), now_ns=0)

    now, rows = 0, []

    def step():
        nonlocal now
        now += NSL
        out = player.tick(now, DT_LOOP)
        player.sync_cmd(out.pose, out.lin_vel, out.ang_vel)
        rows.append((now, out.pose.p.copy(), np.linalg.norm(out.lin_vel), blender.offset_norm[0]))
        return out

    while True:
        out = step()
        if out.pose.p[0] >= 0.03:
            break
    t_obs, pose_obs = now, Pose(rows[-1][1].copy())

    for _ in range(100):
        step()
    t_switch = now

    anchor = Pose(rows[-1][1].copy()) if relative else pose_obs
    anchor_t = now if relative else t_obs
    player.schedule(ChunkTrack(make_chunk(10, 1, 0.003, seq_id=2), anchor, anchor_t), now_ns=now)

    for _ in range(1500):
        step()
    return rows, t_obs, t_switch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    results = {}
    for mode, rel, label in (
        ("offset_decay", False, "offset_decay (world_fixed)"),
        ("shift", False, "shift"),
        ("hard", False, "hard (블렌딩 없음)"),
        ("offset_decay", True, "relative (restart_from_now)"),
    ):
        rows, t_obs, t_sw = run(mode, rel)
        results[label] = (rows, t_obs, t_sw)

    base_rows, t_obs, t_sw = results["offset_decay (world_fixed)"]
    print("=" * 78)
    print("시나리오: x 로 +5cm 이동 중 x=3cm 에서 촬영 -> 100ms 후 x=4cm 에서 'y 로 +3cm' 수신")
    print(f"  t_obs    = {t_obs/1e6:.0f} ms   (촬영, x = 3 cm)")
    print(f"  t_switch = {t_sw/1e6:.0f} ms   (청크 도착, x = 4 cm)")
    print("=" * 78)

    print("\n[ offset_decay ] 전환 전후 명령 궤적 (cm)")
    print(f"{'t(ms)':>7} {'x':>8} {'y':>8} {'|v|(m/s)':>10} {'offset(mm)':>11}")
    marks = [t_sw - 20 * NSL, t_sw - NSL, t_sw + NSL, t_sw + 30 * NSL, t_sw + 100 * NSL, t_sw + 300 * NSL,
             t_sw + 700 * NSL, t_sw + 1400 * NSL]
    for m in marks:
        row = min(base_rows, key=lambda r: abs(r[0] - m))
        tag = " <- 전환" if abs(row[0] - t_sw) <= NSL else ""
        print(f"{row[0]/1e6:7.0f} {row[1][0]*100:8.3f} {row[1][1]*100:8.3f} {row[2]:10.4f} {row[3]*1000:11.2f}{tag}")

    print("\n[ 방식별 비교 ]")
    print(f"{'방식':<30} {'최종 (x, y) cm':>20} {'전환 순간 점프(mm)':>20}")
    for label, (rows, _, t_switch) in results.items():
        pos = np.array([r[1] for r in rows])
        idx = next(i for i, r in enumerate(rows) if r[0] > t_switch)
        jump = np.linalg.norm(pos[idx] - pos[idx - 1]) * 1000
        print(f"{label:<30} {f'({pos[-1][0]*100:.2f}, {pos[-1][1]*100:.2f})':>20} {jump:20.3f}")

    print("\n해석")
    print("  - offset_decay 는 점프 없이 AI 가 의도한 절대 목표 (3, 3) 에 수렴한다.")
    print("  - x 가 4cm 를 약간 넘는 것은 제동 거리다 (0.1 m/s 로 달리던 중이라 즉시 못 선다).")
    print("  - hard 는 같은 곳에 가지만 전환 순간 명령이 10 mm 점프한다 -> 모터 충격.")
    print("  - shift 는 부드럽지만 오프셋이 남는다. 건너뛴 y 진행분까지 잃어 (3.9, 2.4) 에 선다.")
    print("  - relative 는 건너뛰기 없이 모양 전체를 실행한다 (상대 동작 task 용).")

    if args.csv:
        import csv

        with open(args.csv, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow(["t_ms", "mode", "x", "y", "speed", "offset_m"])
            for label, (rows, _, _) in results.items():
                for t, p, v, off in rows:
                    w.writerow([t / 1e6, label, p[0], p[1], v, off])
        print(f"\nCSV 저장: {args.csv}")


if __name__ == "__main__":
    main()
