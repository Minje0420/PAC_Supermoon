"""제어 계층을 실시간으로 돌린다 (가짜 AI + 가짜 로봇).

모니터(tools/ee_monitor.py)가 붙어서 볼 수 있도록 목표 EE pose 를 ZeroMQ 로 흘려보낸다.

    터미널 1:  ./.venv/bin/python tools/run_live.py
    터미널 2:  ./.venv/bin/python tools/ee_monitor.py

가짜 AI 는 같은 프로세스 안의 스레드로 돈다 (지연/지터/누락을 그대로 흉내낸다).
실제 AI 노드를 붙이려면 --ai external 로 두고 tools/fake_ai_node.py 나 진짜 모델을
ipc:///tmp/pac_action 으로 보내면 된다.

파이썬으로 1 kHz 를 정확히 지키기는 어렵다. 기본은 500 Hz 이고, 끝날 때 주기 지터와
overrun 횟수를 찍어준다. 실기에서는 이 루프만 C++ 로 포팅하는 것을 전제로 한다.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control_layer.geometry.se3 import Pose  # noqa: E402
from control_layer.hal_client.sim_hal import SimHal, SimParams  # noqa: E402
from control_layer.ingest.receive_buffer import ChunkReceiveBuffer  # noqa: E402
from control_layer.loop.clock import RTClock, try_set_realtime  # noqa: E402
from control_layer.loop.rt_loop import ControlLoop, LoopConfig  # noqa: E402
from control_layer.policy import PolicyTable  # noqa: E402
from control_layer.protocol.messages import AnchorMode  # noqa: E402
from control_layer.transport.loopback import LoopbackBus, LoopbackPublisher, LoopbackReceiver  # noqa: E402
from tools.fake_ai_node import FakeAiNode, LinePlanner  # noqa: E402

MS = 1_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=500.0, help="제어 루프 주파수")
    ap.add_argument("--ee-endpoint", default="ipc:///tmp/pac_ee", help="모니터로 내보낼 EE pose")
    ap.add_argument("--ai", choices=["internal", "external"], default="internal")
    ap.add_argument("--action-endpoint", default="ipc:///tmp/pac_action", help="--ai external 일 때 청크 수신")
    ap.add_argument("--infer-ms", type=float, default=100.0)
    ap.add_argument("--jitter-ms", type=float, default=30.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--anchor", choices=["obs", "commit"], default="commit")
    ap.add_argument("--duration", type=float, default=0.0, help="0 이면 Ctrl-C 까지 계속")
    ap.add_argument("--stop-ai-at", type=float, default=0.0, help="이 시각 이후 AI 정지 (안전 대기 확인용)")
    ap.add_argument("--rt", action="store_true", help="SCHED_FIFO 시도 (권한 필요)")
    args = ap.parse_args()

    from control_layer.transport.zmq_transport import ZmqPublisher, ZmqReceiver

    period_ns = int(1e9 / args.hz)
    policies = PolicyTable.load(ROOT / "config" / "chunk_policy.json")

    # --- 로봇(시뮬) + 제어 계층 ---
    start = Pose(np.array([0.0, 0.012, 0.0]))
    hal = SimHal(start, SimParams(delay_ms=5.0, tau_s=0.02, noise_m=0.0002))

    bus = LoopbackBus()
    if args.ai == "internal":
        ingest = ChunkReceiveBuffer(LoopbackReceiver(bus), policies)
        chunk_tx = LoopbackPublisher(bus)
    else:
        ingest = ChunkReceiveBuffer(ZmqReceiver(args.action_endpoint, bind=False), policies)
        chunk_tx = None
    ingest.start()

    ee_tx = ZmqPublisher(args.ee_endpoint, bind=True, conflate=False)
    cfg = LoopConfig(period_ns=period_ns, monitor_decim=max(1, int(args.hz / 50)))
    loop = ControlLoop(hal, ingest, policies, cfg, monitor_publisher=None, snapshot_publisher=None)
    loop.monitor_tx = ee_tx

    # --- 가짜 AI 스레드 ---
    stop_flag = threading.Event()
    ai_thread = None
    if args.ai == "internal":
        ai = FakeAiNode(
            LinePlanner(np.zeros(3), np.array([1.0, 0.0, 0.0]), speed=0.03,
                        amp=0.02, wavelength=0.25, align_yaw=True),
            infer_ms=args.infer_ms, jitter_ms=args.jitter_ms, dropout_p=args.dropout,
            anchor_mode=AnchorMode.COMMIT_END if args.anchor == "commit" else AnchorMode.OBS_POSE,
            policy_id=1,
        )
        from control_layer.protocol.chunk_codec import encode_chunk

        def ai_worker() -> None:
            t0 = time.monotonic()
            while not stop_flag.is_set():
                if args.stop_ai_at > 0 and (time.monotonic() - t0) > args.stop_ai_at:
                    time.sleep(0.1)
                    continue
                rec = loop.registry.latest()
                if rec is None:
                    time.sleep(0.01)
                    continue
                t_obs = time.monotonic_ns()
                time.sleep(ai.infer_delay_ns() * 1e-9)  # 추론 중
                if ai.drop():
                    continue
                chunk_tx.send(encode_chunk(ai.make_chunk(rec.snapshot, t_obs, 0.0)))

        ai_thread = threading.Thread(target=ai_worker, daemon=True, name="fake-ai")

    # --- 스냅샷은 같은 프로세스 안에서만 쓰므로 등록부만 채운다 ---
    clock = RTClock(period_ns=period_ns)
    if args.rt:
        print("[live] SCHED_FIFO:", "성공" if try_set_realtime(80) else "실패(권한 없음, 일반 스케줄러로 진행)")

    print(f"[live] 제어 루프 {args.hz:.0f} Hz · EE pose -> {args.ee_endpoint}")
    print(f"[live] AI: {args.ai} (지연 {args.infer_ms}±{args.jitter_ms} ms, 누락 {args.dropout:.0%}, anchor={args.anchor})")
    print("[live] 다른 터미널에서:  ./.venv/bin/python tools/ee_monitor.py")
    print("[live] Ctrl-C 로 종료\n")

    now = clock.start()
    loop.setup(now)
    if ai_thread:
        ai_thread.start()

    t_begin = time.monotonic()
    try:
        while True:
            now = clock.wait_next()
            loop.tick(now)
            if args.duration > 0 and (time.monotonic() - t_begin) > args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.set()
        ingest.stop()
        ee_tx.close()
        print("\n[live] 클럭:", clock.report())
        print(loop.report())


if __name__ == "__main__":
    main()
