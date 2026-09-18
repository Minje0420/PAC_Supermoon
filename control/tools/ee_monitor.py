"""EE pose 모니터 — 제어 계층이 내보내는 값을 받아 브라우저에 표시한다.

제어 계층과 별개 프로세스로 돈다. 제어에는 전혀 관여하지 않는다.

    터미널 1:  ./.venv/bin/python tools/run_live.py      (제어 계층 + 가짜 AI/로봇)
    터미널 2:  ./.venv/bin/python tools/ee_monitor.py    (이 프로그램)  -> http://127.0.0.1:8770

구성
    ZeroMQ SUB 스레드  : 제어 계층의 관찰 채널을 구독해 최신 상태/청크를 들고 있는다
    HTTP + SSE 서버    : 브라우저에 30 Hz 로 밀어준다 (tools/monitor_page.html)

화면
    왼쪽  : 제어 계층 구조도. 각 모듈이 그 순간 넘기고 있는 값이 박스 안에 찍힌다.
    오른쪽: EE pose 그림 (XY 평면도 + XZ 측면도). 실제/명령 pose 와 함께,
            AI 명령 청크가 각각 다른 색으로, **추론을 시작한 순간의 기준 위치(anchor)**
            에 맞춰 찍힌다. 그 사이를 명령이 어떻게 보간해 지나가는지 볼 수 있다.

옵션
    --endpoint  기본 ipc:///tmp/pac_ee   (다른 PC 면 tcp://호스트:5557)
    --port      기본 8770
    --open      기본 브라우저 자동 실행
    --csv FILE  받은 상태 프레임을 CSV 로도 기록
    --terminal  웹 대신 터미널에 한 줄씩 출력 (로그/파이프용)
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control_layer.protocol.messages import ControlMode  # noqa: E402
from control_layer.protocol.monitor_codec import TYPE_CHUNK, TYPE_STATE, decode  # noqa: E402

PAGE = Path(__file__).resolve().parent / "monitor_page.html"
MAX_CHUNKS = 8


class Store:
    """수신 스레드와 HTTP 스레드가 공유하는 최신 상태."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state: dict | None = None
        self.chunks: deque[dict] = deque(maxlen=MAX_CHUNKS)
        self.chunk_rev = 0
        self.n_state = 0
        self.stamps: deque[float] = deque(maxlen=50)

    def put(self, msg: dict) -> None:
        with self.lock:
            if msg.get("type") == TYPE_STATE:
                self.state = msg
                self.n_state += 1
                self.stamps.append(time.monotonic())
            elif msg.get("type") == TYPE_CHUNK:
                self.chunks.append(msg)
                self.chunk_rev += 1

    def snapshot(self, since_rev: int) -> dict:
        with self.lock:
            hz = 0.0
            if len(self.stamps) >= 2:
                dt = self.stamps[-1] - self.stamps[0]
                hz = (len(self.stamps) - 1) / dt if dt > 0 else 0.0
            out = {"state": self.state, "rx_hz": round(hz, 1), "chunk_rev": self.chunk_rev}
            if self.chunk_rev != since_rev:
                out["chunks"] = list(self.chunks)
            return out


def make_handler(store: Store, fps: float):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # 조용히
            pass

        def do_GET(self):  # noqa: N802
            if self.path.startswith("/events"):
                return self._events()
            if self.path.startswith("/state"):
                body = json.dumps(store.snapshot(-1)).encode()
                return self._send(body, "application/json")
            try:
                body = PAGE.read_bytes()
            except OSError:
                body = b"<h1>monitor_page.html not found</h1>"
            return self._send(body, "text/html; charset=utf-8")

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            rev = -1
            try:
                while True:
                    snap = store.snapshot(rev)
                    rev = snap["chunk_rev"]
                    self.wfile.write(b"data: " + json.dumps(snap).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(1.0 / max(fps, 1.0))
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="ipc:///tmp/pac_ee")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--open", action="store_true", help="브라우저 자동 실행")
    ap.add_argument("--csv", default="")
    ap.add_argument("--terminal", action="store_true", help="웹 대신 터미널 출력")
    args = ap.parse_args()

    from control_layer.transport.zmq_transport import ZmqReceiver

    store = Store()
    csv_fp = None
    if args.csv:
        csv_fp = open(args.csv, "w", encoding="utf-8")
        csv_fp.write("t_ns,tick,mode,eef,rate,err_mm,off_mm,"
                     "tgt_x,tgt_y,tgt_z,tgt_rx,tgt_ry,tgt_rz,"
                     "meas_x,meas_y,meas_z,meas_rx,meas_ry,meas_rz\n")
    t0 = {}

    def on_msg(payload: bytes, t_ns: int) -> None:
        try:
            msg = decode(payload)
        except (ValueError, UnicodeDecodeError):
            return
        store.put(msg)
        if msg.get("type") != TYPE_STATE:
            return
        t0.setdefault("t", msg["t_ns"])
        if csv_fp:
            t, m = msg["target"], msg["measured"]
            csv_fp.write(f"{msg['t_ns']},{msg['tick']},{ControlMode(msg['mode']).name},{msg['eef']},"
                         f"{msg['rate']},{msg['err_mm']},{msg['off_mm']},"
                         + ",".join(f"{v:.6f}" for v in t) + "," + ",".join(f"{v:.6f}" for v in m) + "\n")
        if args.terminal:
            el = (msg["t_ns"] - t0["t"]) / 1e9
            print(f"t={el:8.3f}s {ControlMode(msg['mode']).name:<8} rate={msg['rate']:4.2f} "
                  f"eef={msg['eef']} tgt=({t[0]*1000:8.2f},{t[1]*1000:8.2f},{t[2]*1000:8.2f})mm "
                  f"yaw={t[5]*57.2958:7.2f}deg err={msg['err_mm']:5.2f}mm off={msg['off_mm']:5.2f}mm",
                  flush=True)

    rx = ZmqReceiver(args.endpoint, bind=False, conflate=False)
    rx.start(on_msg)
    print(f"[monitor] {args.endpoint} 구독 중")

    srv = None
    if not args.terminal:
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, args.fps))
        srv.daemon_threads = True
        url = f"http://127.0.0.1:{args.port}/"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"[monitor] 화면: {url}")
        if args.open:
            webbrowser.open(url)
    print("[monitor] Ctrl-C 로 종료")

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        rx.stop()
        if srv:
            srv.shutdown()
        if csv_fp:
            csv_fp.close()
            print(f"[monitor] CSV 저장: {args.csv}")
        print(f"[monitor] 종료 (상태 프레임 {store.n_state}개)")


if __name__ == "__main__":
    main()
