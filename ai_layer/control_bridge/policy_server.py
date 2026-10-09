#!/usr/bin/env python
"""정책 서버 — GPU PC에서 ACT 체크포인트를 들고 있다가 원격 ai_node(Jetson Thor 등)의 요청에 청크를 돌려준다.

    [Thor] 제어 계층 ⇄(ipc) ai_node --policy-server tcp://<PC>:5560 ──REQ/REP──> [PC] policy_server.py

ai_node는 카메라·스냅샷·청크 조립·제어 계층 연결을 그대로 하고, 모델 추론(ChunkPredictor.predict)만 여기로 보낸다.
제어 계층 쪽 통신(ipc)과 ActionChunk 형식은 바뀌지 않는다.

메시지 (ZeroMQ REQ/REP, multipart):
  요청: [header(JSON), wrist(uint8 H*W*3), overview(uint8, 선택)]
        header = {"v":1, "req_id":int, "h":H, "w":W, "state":[9], "env_state":[5] 또는 null, "overview":bool}
        env_state가 null이면 서버가 손목 이미지에서 seam 특징을 계산한다.
  응답: [header(JSON), chunk(float32 T*7)]
        header = {"v":1, "req_id":int, "shape":[T,7], "infer_ms":float, "error":null 또는 문자열}
이미지는 압축 없이 보낸다 — 학습 데이터와 화질을 똑같이 맞추기 위함(320x240 두 장 ≈ 460KB).

실행 (이 PC):
  PYTHONPATH=. .venv/bin/python ai_layer/control_bridge/policy_server.py --checkpoint outputs/bc_piper_psim_all130/last
  # 기본 tcp://*:5560 에서 대기. Tailscale이면 Thor에서 tcp://<이 PC의 tailscale IP>:5560 으로 접속.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PROTOCOL_VERSION = 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--bind", default="tcp://*:5560")
    ap.add_argument("--device", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    import torch
    import zmq

    from ai_layer.bc_inference import load_bc_checkpoint, predict_chunk_np
    from ai_layer.configs.so101_act_bc import IMAGE_KEY, OVERVIEW_IMAGE_KEY
    from ai_layer.perception.seam_cv import SeamGrooveDetector
    from ai_layer.perception.seam_features import seam_features_from_rgb

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    policy, pre, post = load_bc_checkpoint(args.checkpoint, device=device)
    uses_overview = OVERVIEW_IMAGE_KEY in policy.config.image_features
    seam = SeamGrooveDetector()

    def infer(header: dict, frames: list[bytes]) -> np.ndarray:
        h, w = int(header["h"]), int(header["w"])
        wrist = np.frombuffer(frames[0], dtype=np.uint8).reshape(h, w, 3)
        env = header.get("env_state")
        env = np.asarray(env, dtype=np.float32) if env is not None else seam_features_from_rgb(seam, wrist)
        obs = {
            IMAGE_KEY: np.transpose(wrist.astype(np.float32) / 255.0, (2, 0, 1)),
            "observation.state": np.asarray(header["state"], dtype=np.float32),
            "observation.environment_state": env,
        }
        if uses_overview and header.get("overview") and len(frames) > 1:
            ov = np.frombuffer(frames[1], dtype=np.uint8).reshape(h, w, 3)
            obs[OVERVIEW_IMAGE_KEY] = np.transpose(ov.astype(np.float32) / 255.0, (2, 0, 1))
        return predict_chunk_np(policy, pre, post, obs).astype(np.float32)

    # 첫 추론은 CUDA 초기화로 느리므로 미리 한 번 돌린다
    dummy = {"h": 240, "w": 320, "state": [0.3, 0, 0.25, -1, 0, 0, 0, 1, 0], "env_state": None, "overview": uses_overview}
    infer(dummy, [bytes(240 * 320 * 3)] * 2)

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(args.bind)
    print(f"[policy-server] {args.checkpoint} on {device} (overview 입력 {'사용' if uses_overview else '안 씀'}) — {args.bind}",
          flush=True)

    n, hist = 0, []
    try:
        while True:
            frames = sock.recv_multipart()
            t0 = time.monotonic()
            reply = {"v": PROTOCOL_VERSION, "req_id": None, "shape": [0, 7], "infer_ms": 0.0, "error": None}
            chunk = np.zeros((0, 7), dtype=np.float32)
            try:
                header = json.loads(frames[0])
                reply["req_id"] = header.get("req_id")
                if header.get("v") != PROTOCOL_VERSION:
                    raise ValueError(f"protocol v{header.get('v')} != v{PROTOCOL_VERSION}")
                chunk = infer(header, frames[1:])
                reply["shape"] = list(chunk.shape)
            except Exception as e:  # noqa: BLE001 — 클라이언트에 그대로 알리고 서버는 계속 돈다
                reply["error"] = f"{type(e).__name__}: {e}"
            reply["infer_ms"] = (time.monotonic() - t0) * 1e3
            sock.send_multipart([json.dumps(reply).encode(), chunk.tobytes()])
            n += 1
            hist.append(reply["infer_ms"])
            if not args.quiet and (n % 30 == 1 or reply["error"]):
                print(f"[policy-server] req={reply['req_id']} n={n} infer={reply['infer_ms']:.1f}ms"
                      + (f" ERROR {reply['error']}" if reply["error"] else ""), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close(0)
        if hist:
            a = np.array(hist)
            print(f"[policy-server] done. requests={n} p50={np.median(a):.1f}ms p95={np.percentile(a, 95):.1f}ms")


if __name__ == "__main__":
    main()
