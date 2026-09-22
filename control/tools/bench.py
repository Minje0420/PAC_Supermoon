"""제어 계층 성능 측정 (미션 요구사항 ⑤).

측정하는 것
    - 제어주기와 지터                      (목표 1 kHz, ±100 us)
    - 틱 연산시간 (주기 예산 대비 여유)
    - AI 추론시간 및 추론 주기
    - 추론 결과가 제어값에 반영되기까지의 End-to-End 지연
    - AI 연산 부하 변화에 따른 실시간 성능 비교
    - 정상 / 지연 / 손실 / 단절 조건별 동작 결과

AI 연산 부하 모드 (미션 필수 고려사항: "AI 추론 연산이 제어 루프 주기에 영향을 주지 않도록
실행환경을 분리해야 함" 을 실제 숫자로 보이기 위한 것)
    none        부하 없음 (기준선)
    process-py  thread-py 와 똑같은 파이썬 연산을 별도 프로세스에서 -> 같은 부하로 분리 효과만 비교
    thread-py   같은 프로세스의 파이썬 스레드에서 연산  -> GIL 경쟁까지 겹친다 (최악)
    thread-np   같은 프로세스의 numpy 스레드           -> GIL 은 풀리고 CPU 만 경쟁
    process     별도 프로세스에서 numpy 연산            -> 권장 구성 (경쟁은 CPU 뿐)

실행
    ./.venv/bin/python tools/bench.py                       # 기본 조합
    ./.venv/bin/python tools/bench.py --hz 1000 --secs 10
    ./.venv/bin/python tools/bench.py --conditions normal disconnect --loads none process
    ./.venv/bin/python tools/bench.py --rt                  # SCHED_FIFO 시도 (권한 필요)
    ./.venv/bin/python tools/bench.py --out results/        # JSON/CSV 저장
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import platform
import subprocess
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
from control_layer.metrics.report import format_compare, format_summary, save_csv, save_json  # noqa: E402
from control_layer.policy import PolicyTable  # noqa: E402
from control_layer.protocol.chunk_codec import encode_chunk  # noqa: E402
from control_layer.protocol.messages import AnchorMode  # noqa: E402
from control_layer.transport.loopback import LoopbackBus, LoopbackPublisher, LoopbackReceiver  # noqa: E402
from tools.fake_ai_node import FakeAiNode, LinePlanner  # noqa: E402

# 조건: (추론시간 ms, 지터 ms, 누락률, 도중에 AI 를 끊을 시각 비율)
CONDITIONS = {
    "normal":     dict(infer_ms=100.0, jitter_ms=20.0, dropout=0.0, cut_at=0.0),
    "delayed":    dict(infer_ms=250.0, jitter_ms=80.0, dropout=0.0, cut_at=0.0),
    "lossy":      dict(infer_ms=100.0, jitter_ms=20.0, dropout=0.30, cut_at=0.0),
    "disconnect": dict(infer_ms=100.0, jitter_ms=20.0, dropout=0.0, cut_at=0.5),
}
LOADS = ("none", "thread-py", "thread-np", "process", "process-py")


# ----------------------------------------------------------------------
# AI 연산 부하 생성기
# ----------------------------------------------------------------------
def _burn_py(stop) -> None:
    x = 0.0
    while not stop.is_set():
        for i in range(200_000):       # 순수 파이썬 -> GIL 을 잡고 있다
            x += i * 0.5
        if x > 1e18:
            x = 0.0


def _burn_np(stop, n: int = 220) -> None:
    a = np.random.rand(n, n)
    b = np.random.rand(n, n)
    while not stop.is_set():
        a = (a @ b) * 0.0 + np.random.rand(n, n)   # numpy 는 GIL 을 놓는다


def _burn_proc_py() -> None:  # pragma: no cover - 별도 프로세스
    """thread-py 와 똑같은 순수 파이썬 연산을 별도 프로세스에서. 같은 부하로 분리 효과만 비교한다."""
    x = 0.0
    try:
        while True:
            for i in range(200_000):
                x += i * 0.5
            if x > 1e18:
                x = 0.0
    except KeyboardInterrupt:
        pass


def _burn_proc(n: int = 220) -> None:  # pragma: no cover - 별도 프로세스
    a = np.random.rand(n, n)
    b = np.random.rand(n, n)
    try:
        while True:
            a = (a @ b) * 0.0 + np.random.rand(n, n)
    except KeyboardInterrupt:
        pass


class Load:
    def __init__(self, kind: str, workers: int = 1) -> None:
        self.kind = kind
        self.workers = workers
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._procs: list[mp.Process] = []

    def start(self) -> None:
        if self.kind == "none":
            return
        if self.kind in ("process", "process-py"):
            target = _burn_proc_py if self.kind == "process-py" else _burn_proc
            for _ in range(self.workers):
                p = mp.Process(target=target, daemon=True)
                p.start()
                self._procs.append(p)
            return
        fn = _burn_py if self.kind == "thread-py" else _burn_np
        for _ in range(self.workers):
            t = threading.Thread(target=fn, args=(self._stop,), daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.0)
        for p in self._procs:
            p.terminate()
            p.join(timeout=1.0)


# ----------------------------------------------------------------------
def run_case(condition: str, load_kind: str, hz: float, secs: float,
             anchor: str = "commit", workers: int = 1, seed: int = 0) -> dict:
    cond = CONDITIONS[condition]
    period_ns = int(1e9 / hz)
    policies = PolicyTable.load(ROOT / "config" / "chunk_policy.json")

    hal = SimHal(Pose(np.array([0.0, 0.012, 0.0])), SimParams(delay_ms=5.0, tau_s=0.02, noise_m=0.0002, seed=seed))
    bus = LoopbackBus()
    ingest = ChunkReceiveBuffer(LoopbackReceiver(bus), policies)
    ingest.start()
    chunk_tx = LoopbackPublisher(bus)

    cfg = LoopConfig(period_ns=period_ns, monitor_decim=0, log_enabled=False)
    loop = ControlLoop(hal, ingest, policies, cfg)

    ai = FakeAiNode(
        LinePlanner(np.zeros(3), np.array([1.0, 0.0, 0.0]), speed=0.03, amp=0.02, wavelength=0.25, align_yaw=True),
        infer_ms=cond["infer_ms"], jitter_ms=cond["jitter_ms"], dropout_p=cond["dropout"],
        anchor_mode=AnchorMode.COMMIT_END if anchor == "commit" else AnchorMode.OBS_POSE,
        policy_id=1, seed=seed,
    )

    stop = threading.Event()
    t_begin = time.monotonic()
    cut_at = cond["cut_at"] * secs

    def ai_worker() -> None:
        while not stop.is_set():
            if cut_at > 0 and (time.monotonic() - t_begin) > cut_at:
                time.sleep(0.05)
                continue
            rec = loop.registry.latest()
            if rec is None:
                time.sleep(0.01)
                continue
            t_obs = time.monotonic_ns()
            time.sleep(ai.infer_delay_ns() * 1e-9)   # 추론 중 (부하는 Load 가 따로 건다)
            if ai.drop() or stop.is_set():
                continue
            chunk_tx.send(encode_chunk(ai.make_chunk(rec.snapshot, t_obs, 0.0)))

    load = Load(load_kind, workers)
    load.start()
    ai_thread = threading.Thread(target=ai_worker, daemon=True, name="fake-ai")

    clock = RTClock(period_ns=period_ns)
    now = clock.start()
    loop.setup(now)
    ai_thread.start()
    try:
        while (time.monotonic() - t_begin) < secs:
            now = clock.wait_next()
            loop.tick(now)
    finally:
        stop.set()
        load.stop()
        ingest.stop()

    sm = loop.metrics.summary()
    sm["events"] = {k: v for k, v in sm["events"].items() if not k.startswith("chunk_accepted")}
    return {"condition": condition, "load": load_kind, "summary": sm}


# ----------------------------------------------------------------------
def env_info(rt_ok: bool) -> str:
    try:
        gov = subprocess.run(["cat", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"],
                             capture_output=True, text=True, timeout=1).stdout.strip()
    except Exception:
        gov = "?"
    return (f"커널 {platform.release()} · CPU {mp.cpu_count()} 코어 · governor {gov or '?'}\n"
            f"스케줄러 SCHED_FIFO: {'적용' if rt_ok else '미적용(일반 스케줄러)'} · "
            f"Python {platform.python_version()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=1000.0)
    ap.add_argument("--secs", type=float, default=8.0)
    ap.add_argument("--conditions", nargs="+", default=["normal", "delayed", "lossy", "disconnect"],
                    choices=list(CONDITIONS))
    ap.add_argument("--loads", nargs="+", default=["none", "thread-py", "process"], choices=list(LOADS))
    ap.add_argument("--anchor", choices=["obs", "commit"], default="commit")
    ap.add_argument("--workers", type=int, default=1, help="부하 워커 수")
    ap.add_argument("--rt", action="store_true", help="SCHED_FIFO 시도")
    ap.add_argument("--out", default="", help="결과를 저장할 디렉터리")
    args = ap.parse_args()

    rt_ok = try_set_realtime(80) if args.rt else False
    print(env_info(rt_ok))
    print(f"조건 {args.conditions} × 부하 {args.loads} · 각 {args.secs:.0f}s @ {args.hz:.0f} Hz\n")

    rows = []
    # 1) 조건별 (부하 없음)
    for cond in args.conditions:
        print(f"  … {cond:<11} load=none", flush=True)
        rows.append(run_case(cond, "none", args.hz, args.secs, args.anchor, args.workers))
    # 2) 부하별 (정상 조건)
    for load in args.loads:
        if load == "none":
            continue
        print(f"  … normal      load={load}", flush=True)
        rows.append(run_case("normal", load, args.hz, args.secs, args.anchor, args.workers))

    print()
    base = next(r for r in rows if r["condition"] == "normal" and r["load"] == "none")
    print(format_summary(base["summary"], "제어 계층 성능 측정 — 정상 조건, 부하 없음"))
    print()
    print(format_compare(rows))

    # 미션 목표 대비 판정
    print("\n[미션 목표 대비]")
    j = base["summary"]["cycle_jitter_us"]
    print(f"  제어주기 {base['summary']['target_hz']:.0f} Hz · 지터 목표 ±100 us")
    print(f"  → 지터 p95 {j.get('p95', 0):.1f} us, 목표 이내 {base['summary']['cycle_in_target_pct']:.2f} %")
    worst = max(rows, key=lambda r: r["summary"]["cycle_jitter_us"].get("p95", 0))
    print(f"  → 최악 조합: {worst['condition']} / {worst['load']} "
          f"(지터 p95 {worst['summary']['cycle_jitter_us'].get('p95', 0):.1f} us, "
          f"목표 이내 {worst['summary']['cycle_in_target_pct']:.1f} %)")

    if args.out:
        outdir = Path(args.out)
        payload = {"env": env_info(rt_ok), "hz": args.hz, "secs": args.secs, "runs": rows}
        print("\nJSON:", save_json(outdir / "bench.json", payload))
        print("CSV :", save_csv(outdir / "bench.csv", rows))


if __name__ == "__main__":
    main()
