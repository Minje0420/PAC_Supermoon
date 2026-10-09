"""제어 계층 전체 파이프라인 시뮬레이션 (가상 시간, 실로봇/실모델 없이).

가짜 AI(지연 + 지터 + 누락) -> 제어 계층 -> 가짜 로봇(추종 지연) 을 그대로 돌린다.

용접선(월드 x축, y=z=0)에서 1 cm 벗어난 곳에서 출발해 선에 붙어 따라가게 하고,
**측정 EEF 의 선 이탈 거리**를 오차로 잰다.

실행 예
    ./.venv/bin/python tools/run_sim.py                      # 지연 보정 ON (anchor=obs)
    ./.venv/bin/python tools/run_sim.py --anchor commit      # 약속 끝 기준 계획 (L1)
    ./.venv/bin/python tools/run_sim.py --naive              # 지연 보정 OFF (비교용)
    ./.venv/bin/python tools/run_sim.py --stop-at 3.0        # 3초 뒤 AI 정지 -> 안전 대기 확인
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control_layer.geometry.se3 import Pose  # noqa: E402
from control_layer.hal_client.sim_hal import SimHal, SimParams  # noqa: E402
from control_layer.ingest.receive_buffer import ChunkReceiveBuffer  # noqa: E402
from control_layer.loop.clock import SimClock  # noqa: E402
from control_layer.loop.rt_loop import ControlLoop, LoopConfig  # noqa: E402
from control_layer.policy import PolicyTable  # noqa: E402
from control_layer.protocol.messages import ActionChunk, AnchorMode, ControlMode  # noqa: E402
from control_layer.transport.loopback import LoopbackBus, LoopbackReceiver  # noqa: E402
from tools.fake_ai_node import FakeAiNode, LinePlanner  # noqa: E402

MS = 1_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--infer-ms", type=float, default=100.0)
    ap.add_argument("--jitter-ms", type=float, default=30.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--anchor", choices=["obs", "commit"], default="obs")
    ap.add_argument("--naive", action="store_true", help="지연 보정 OFF (현재 pose 기준 즉시 전환)")
    ap.add_argument("--stop-at", type=float, default=0.0, help="이 시각 이후 AI 정지")
    ap.add_argument("--csv", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--curve", type=float, default=0.02, help="용접선 사인 진폭 [m], 0 이면 직선")
    args = ap.parse_args()

    policies = PolicyTable.load(ROOT / "config" / "chunk_policy.json")
    policy_id = 1
    if args.naive:
        # 비교용: 시간 정렬도 블렌딩도 하지 않는 정책
        pol = policies.get(1)
        pol.time_align = "restart"
        pol.reanchor = "hard"

    start = Pose(np.array([0.0, 0.01, 0.0]))  # 용접선에서 1 cm 벗어난 곳에서 출발
    hal = SimHal(start, SimParams(delay_ms=5.0, tau_s=0.02, noise_m=0.0002, seed=args.seed))
    ingest = ChunkReceiveBuffer(LoopbackReceiver(LoopbackBus()), policies)
    loop = ControlLoop(hal, ingest, policies, LoopConfig(default_policy_id=policy_id))
    clock = SimClock()

    anchor_mode = AnchorMode.COMMIT_END if args.anchor == "commit" else AnchorMode.OBS_POSE
    ai = FakeAiNode(
        LinePlanner(
            start=np.zeros(3),
            direction=np.array([1.0, 0.0, 0.0]),
            speed=0.03,
            amp=args.curve,
            wavelength=0.25,
            align_yaw=True,
        ),
        infer_ms=args.infer_ms,
        jitter_ms=args.jitter_ms,
        dropout_p=args.dropout,
        anchor_mode=anchor_mode,
        policy_id=policy_id,
        seed=args.seed,
    )

    now = clock.start()
    loop.setup(now)
    t0 = now
    next_capture = now
    pending: list[tuple[int, int, object]] = []  # (도착 시각, t_obs, snapshot)
    n_sent = 0

    for _ in range(int(args.duration * 1000)):
        now = clock.wait_next()
        elapsed = (now - t0) * 1e-9
        stopped = args.stop_at > 0 and elapsed > args.stop_at

        # 촬영 -> 추론 시작
        # 추론은 한 번에 하나만 돈다 (GPU 하나로 모델 하나를 돌리는 실제 상황).
        # 여러 추론을 겹쳐 돌리면 제어 계층이 AI 에게 준 '약속'이 계속 깨진다:
        # 33ms 마다 궤적을 갈아끼우면서 "100ms 동안 이 궤적대로 간다"고 말하는 셈이 된다.
        if now >= next_capture and not stopped and not pending:
            rec = loop.registry.latest()
            if rec is not None:
                pending.append((now + ai.infer_delay_ns(), now, rec.snapshot))
            next_capture = now + 33 * MS

        # 추론 완료 -> 청크 도착
        while pending and pending[0][0] <= now:
            _, t_obs, snap = pending.pop(0)
            if ai.drop():
                continue
            chunk: ActionChunk = ai.make_chunk(snap, t_obs, elapsed)
            loop.ingest.inject(chunk, t_recv_ns=now)
            n_sent += 1

        loop.tick(now)

    # ------------------------------------------------------------------
    rows = loop.log.rows
    meas = np.array([[r.meas_x, r.meas_y, r.meas_z] for r in rows])
    t = np.array([r.t_ns for r in rows]) * 1e-9
    settle = t > (t[0] + 1.5)  # 초기 수렴 구간 제외
    # 용접선까지의 최근접 거리 (곡선이므로 촘촘히 샘플링해서 최소 거리)
    ss = np.linspace(-0.05, max(0.3, meas[:, 0].max() + 0.05), 4000)
    seam = np.array([ai.planner.seam_point(v) for v in ss])
    lateral = np.array([np.min(np.linalg.norm(seam - m, axis=1)) for m in meas])

    print("=" * 70)
    mode_txt = "naive (지연 보정 OFF)" if args.naive else f"anchor={args.anchor}"
    print(f"설정: {mode_txt}  infer={args.infer_ms}±{args.jitter_ms}ms  dropout={args.dropout}")
    print("=" * 70)
    print(f"청크 송신 {n_sent}, 채택 {loop.events.get('chunk_accepted', 0)}")
    print(f"용접선 이탈(정착 후): 평균 {lateral[settle].mean()*1000:.2f} mm, "
          f"p95 {np.percentile(lateral[settle], 95)*1000:.2f} mm, 최대 {lateral[settle].max()*1000:.2f} mm")
    print(f"진행 거리: x = {meas[-1,0]*100:.1f} cm")
    print()
    print(loop.report())
    if args.stop_at > 0:
        print(f"\nAI 정지 후 최종 모드: {loop.mode.mode.name} (기대: HOLDING 또는 FAULT)")
        assert loop.mode.mode in (ControlMode.HOLDING, ControlMode.FAULT)
    if args.csv:
        print("\nCSV:", loop.log.to_csv(args.csv))


if __name__ == "__main__":
    main()
