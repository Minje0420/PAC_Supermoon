#!/usr/bin/env python
"""추론 지연 벤치마크 (로봇 쪽). 어느 PC/네트워크에서든 같은 방법으로 잰다.

pac2026_dataset ai_layer/tools/bench_inference.py 를 원격 추론 구조에 맞게 옮긴 것. 모델(seam 특징·전처리·ACT
forward·후처리)은 서버가 돌리므로 서버 쪽 시간은 policy_server 가 응답에 실어 주는 infer_ms 로 받는다.

잰다: 앵커+좌표 변환 / 서버 왕복(= 서버 추론 + 네트워크·직렬화) / 청크 좌표 변환 / ActionChunk 조립+인코딩 /
      끝-끝(AiNode.step). --policy-server 가 없으면 0 청크로 클라이언트 쪽 비용만 잰다.

실행:
  PYTHONPATH= .venv/bin/python -m ai_client.bench_inference --policy-server tcp://<서버>:5560
  PYTHONPATH= .venv/bin/python -m ai_client.bench_inference                    # 서버 없이 클라이언트 비용만
옵션: --n 200  --no-overview  --state-frame control  --json out.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_client.ai_node import (  # noqa: E402
    CHUNK_SIZE,
    DT_AI_SEC,
    IMAGE_KEY,
    OBS_STATE,
    OVERVIEW_IMAGE_KEY,
    AiNode,
    BlankImageSource,
    DryRunSink,
    FakeSnapshotSource,
    RemotePredictor,
    ZeroPredictor,
)
from ai_client.chunk_builder import build_action_chunk  # noqa: E402
from ai_client.protocol import AnchorMode, encode_chunk  # noqa: E402
from ai_client.snapshot_adapter import choose_anchor  # noqa: E402

MAX_AGE_MS = 300.0  # control/config/chunk_policy.json policy_id=1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-server", default=None, help="예: tcp://100.x.y.z:5560 (없으면 0 청크)")
    ap.add_argument("--policy-timeout-ms", type=int, default=2000)
    ap.add_argument("--state-frame", choices=["control", "piper_hal_tcp"], default="piper_hal_tcp")
    ap.add_argument("--no-overview", action="store_true", help="고정 카메라 이미지 없이 손목 이미지만 보낸다")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    predictor = RemotePredictor(args.policy_server, args.policy_timeout_ms) if args.policy_server else ZeroPredictor()
    frame = None
    if args.state_frame == "piper_hal_tcp":
        from ai_client.frame_adapter import PiperTcpToFlange

        frame = PiperTcpToFlange()

    print(f"=== 환경: {platform.node()} | {platform.processor() or platform.machine()} | "
          f"서버 {args.policy_server or '없음 (0 청크)'} | state_frame {args.state_frame} ===")
    print(f"청크 {CHUNK_SIZE}걸음 × {DT_AI_SEC*1000:.2f} ms = {CHUNK_SIZE*DT_AI_SEC*1000:.0f} ms 분량")

    snaps = FakeSnapshotSource()
    img = BlankImageSource().img
    ov = None if args.no_overview else BlankImageSource().img.copy()

    def timeit(fn, n=args.n, warm=20):
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t) * 1e3)
        return np.array(ts)

    results = {}

    def row(name, a):
        a = np.asarray(a)
        results[name] = {"p50": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max())}
        print(f"  {name:32s} p50 {np.median(a):7.2f} ms   p95 {np.percentile(a, 95):7.2f} ms   max {a.max():7.2f} ms")

    print(f"\n=== 단계별 ({args.n}회, 워밍업 20회 제외) ===")
    choice = choose_anchor(snaps.latest(), AnchorMode.COMMIT_END)

    def anchor():
        c = choose_anchor(snaps.latest(), AnchorMode.COMMIT_END)
        return frame.state9(c.anchor_pose7) if frame is not None else c.state9

    row("① 앵커 + state 좌표 변환", timeit(anchor))
    obs = {IMAGE_KEY: img, OBS_STATE: anchor()}
    if ov is not None:
        obs[OVERVIEW_IMAGE_KEY] = ov
    server_ms: list[float] = []

    def remote():
        predictor.predict(obs)
        server_ms.append(getattr(predictor, "last_server_ms", float("nan")))

    rt = timeit(remote)
    row("② 서버 왕복", rt)
    sv = np.array(server_ms[-args.n:])
    if np.isfinite(sv).all():
        row("   ㄴ 서버 추론 (infer_ms)", sv)
        row("   ㄴ 네트워크 + 직렬화", rt - sv)
    mc = predictor.predict(obs)
    if frame is not None:
        row("③ 청크 좌표 변환 (플랜지→TCP)", timeit(lambda: frame.chunk_to_tcp(mc, choice.anchor_pose7)))
    row("④ ActionChunk 조립+인코딩", timeit(lambda: encode_chunk(build_action_chunk(mc, seq_id=1, snap_id=1, t_obs_ns=0))))

    print(f"\n=== 끝-끝 AiNode.step ({args.n}회) ===")
    node = AiNode(predictor, snaps, BlankImageSource(), DryRunSink(), verbose=False, frame=frame,
                  overview_images=None if args.no_overview else BlankImageSource())
    t = time.perf_counter()
    node.step()
    first = (time.perf_counter() - t) * 1e3
    a = timeit(node.step)
    row("전체 step", a)
    print(f"  첫 step {first:.0f} ms | 제어 max_age {MAX_AGE_MS:.0f} ms 대비 여유 {MAX_AGE_MS - np.percentile(a, 95):.0f} ms | "
          f"33 ms 주기 시 점유 {np.median(a) / 33.33 * 100:.0f}%")
    if args.json:
        Path(args.json).write_text(json.dumps({"host": platform.node(), "server": args.policy_server, "first_ms": first,
                                               **results}, indent=2, ensure_ascii=False))
        print(f"  -> {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
