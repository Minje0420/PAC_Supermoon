"""시각화용 트레이스 내보내기.

run_sim 과 같은 시뮬레이션을 여러 설정으로 돌린 뒤, 웹 페이지에서 쓸 수 있게
JSON 하나로 묶어 내보낸다.

담기는 것
    - 1 kHz 명령/목표/측정 EE pose (다운샘플)
    - 청크가 도착할 때마다의 액션 시퀀스 (절대 좌표로 변환된 knot 들)
    - 모드, 재생 배율, 블렌딩 오프셋, 추적 오차
    - 용접선(정답) 폴리라인

실행:  ./.venv/bin/python tools/export_trace.py -o /tmp/trace.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control_layer.geometry.se3 import Pose, log_so3  # noqa: E402
from control_layer.hal_client.sim_hal import SimHal, SimParams  # noqa: E402
from control_layer.ingest.receive_buffer import ChunkReceiveBuffer  # noqa: E402
from control_layer.loop.clock import SimClock  # noqa: E402
from control_layer.loop.rt_loop import ControlLoop, LoopConfig  # noqa: E402
from control_layer.policy import PolicyTable  # noqa: E402
from control_layer.protocol.messages import AnchorMode  # noqa: E402
from control_layer.transport.loopback import LoopbackBus, LoopbackReceiver  # noqa: E402
from tools.fake_ai_node import FakeAiNode, LinePlanner  # noqa: E402

MS = 1_000_000


def r(x, n=5):
    return round(float(x), n)


def run_case(name: str, label: str, desc: str, *, anchor="obs", naive=False, infer_ms=100.0,
             jitter_ms=30.0, dropout=0.05, duration=6.0, stop_at=0.0, curve=0.02, seed=0) -> dict:
    policies = PolicyTable.load(ROOT / "config" / "chunk_policy.json")
    pol = policies.get(1)
    if naive:
        pol.time_align = "restart"
        pol.reanchor = "hard"

    start = Pose(np.array([0.0, 0.012, 0.0]))
    hal = SimHal(start, SimParams(delay_ms=5.0, tau_s=0.02, noise_m=0.0002, seed=seed))
    ingest = ChunkReceiveBuffer(LoopbackReceiver(LoopbackBus()), policies)
    loop = ControlLoop(hal, ingest, policies, LoopConfig(default_policy_id=1))
    clock = SimClock()

    planner = LinePlanner(
        start=np.zeros(3), direction=np.array([1.0, 0.0, 0.0]), speed=0.03,
        amp=curve, wavelength=0.25, align_yaw=True,
    )
    ai = FakeAiNode(
        planner, infer_ms=infer_ms, jitter_ms=jitter_ms, dropout_p=dropout,
        anchor_mode=AnchorMode.COMMIT_END if anchor == "commit" else AnchorMode.OBS_POSE,
        policy_id=1, seed=seed,
    )

    now = clock.start()
    loop.setup(now)
    t0 = now
    chunks: list[dict] = []

    def on_track(track, now_ns, skipped):
        chunks.append({
            "t": r((now_ns - t0) / 1e6, 1),                     # 도착 시각 [ms]
            "t_anchor": r((track.anchor_time_ns - t0) / 1e6, 1),  # 기준 시각 [ms]
            "seq": int(track.seq_id),
            "skip": r(skipped, 2),                              # 건너뛴 스텝 수
            "dt": r(track.dt_ns / 1e6, 1),
            "knots": [[r(p[0]), r(p[1]), r(log_so3(q)[2], 4)] for p, q in zip(track.pos, track.quat)],
        })

    loop.on_track_accepted = on_track

    next_capture = now
    pending: list[tuple[int, int, object]] = []
    n_sent = 0
    drops: list[float] = []

    for _ in range(int(duration * 1000)):
        now = clock.wait_next()
        elapsed = (now - t0) * 1e-9
        stopped = stop_at > 0 and elapsed > stop_at
        if now >= next_capture and not stopped and not pending:
            rec = loop.registry.latest()
            if rec is not None:
                pending.append((now + ai.infer_delay_ns(), now, rec.snapshot))
            next_capture = now + 33 * MS
        while pending and pending[0][0] <= now:
            _, t_obs, snap = pending.pop(0)
            if ai.drop():
                drops.append(r((now - t0) / 1e6, 1))
                continue
            loop.ingest.inject(ai.make_chunk(snap, t_obs, elapsed), t_recv_ns=now)
            n_sent += 1
        loop.tick(now)

    # ---- 트레이스 (4 ms 간격으로 다운샘플) ----
    rows = loop.log.rows[::4]
    meas = np.array([[x.meas_x, x.meas_y, x.meas_z] for x in loop.log.rows])
    ss = np.linspace(-0.03, max(0.3, float(meas[:, 0].max()) + 0.05), 3000)
    seam = np.array([planner.seam_point(v) for v in ss])
    lateral = np.array([np.min(np.linalg.norm(seam - m, axis=1)) for m in meas])
    t_all = np.array([x.t_ns for x in loop.log.rows]) * 1e-9
    settle = t_all > (t_all[0] + 1.5)

    trace = {
        "t": [r((x.t_ns - t0) / 1e6, 1) for x in rows],
        "cmd": [[r(x.cmd_x), r(x.cmd_y), r(x.cmd_rz, 4)] for x in rows],
        "tgt": [[r(x.tgt_x), r(x.tgt_y), r(x.tgt_rz, 4)] for x in rows],
        "meas": [[r(x.meas_x), r(x.meas_y), r(x.meas_rz, 4)] for x in rows],
        "err": [r(x.track_err_m * 1000, 3) for x in rows],
        "lat": [r(v * 1000, 3) for v in lateral[::4]],
        "off": [r(x.offset_m * 1000, 3) for x in rows],
        "rate": [r(x.rate, 3) for x in rows],
        "mode": [int(x.mode) for x in rows],
        "eef": [int(x.eef) for x in rows],
    }

    return {
        "name": name,
        "label": label,
        "desc": desc,
        "params": {"anchor": anchor, "naive": naive, "infer_ms": infer_ms,
                   "jitter_ms": jitter_ms, "dropout": dropout, "stop_at": stop_at},
        "trace": trace,
        "chunks": chunks,
        "drops": drops,
        "summary": {
            "sent": n_sent,
            "accepted": loop.events.get("chunk_accepted", 0),
            "skipped": loop.events.get("skipped_steps", 0),
            "lat_mean_mm": r(float(lateral[settle].mean()) * 1000, 3),
            "lat_p95_mm": r(float(np.percentile(lateral[settle], 95)) * 1000, 3),
            "progress_cm": r(float(meas[-1, 0]) * 100, 2),
            "latency_p95_ms": r(loop.latency.p95_ms, 1),
            "jitter_ms": r(loop.latency.jitter_ms, 1),
            "final_mode": loop.mode.mode.name,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="/tmp/trace.json")
    args = ap.parse_args()

    cases = [
        run_case("obs", "지연 보정 ON (관측 기준)",
                 "청크를 t_obs 시점 pose 에 앵커하고, 지나간 스텝은 건너뛰고, 전환 간극은 오프셋 감쇠로 흡수",
                 anchor="obs"),
        run_case("commit", "지연 보정 ON (약속 끝 기준)",
                 "AI 가 '추론이 끝날 때 로봇이 있을 위치'를 기준으로 계획 → 건너뛸 스텝이 거의 없다",
                 anchor="commit"),
        run_case("naive", "지연 보정 OFF (비교용)",
                 "시간 정렬도 블렌딩도 없이 현재 pose 기준으로 즉시 전환",
                 naive=True),
        run_case("stop", "AI 가 3초 뒤 끊김",
                 "남은 청크를 재생하다 감속(DRAINING) → 정지(HOLDING, 펌프 OFF) → FAULT",
                 anchor="obs", stop_at=3.0),
    ]

    planner = LinePlanner(start=np.zeros(3), direction=np.array([1.0, 0.0, 0.0]),
                          speed=0.03, amp=0.02, wavelength=0.25, align_yaw=True)
    ss = np.linspace(-0.01, 0.26, 200)
    seam = [[r(p[0]), r(p[1])] for p in (planner.seam_point(v) for v in ss)]

    payload = {"seam": seam, "cases": cases}
    Path(args.out).write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size = Path(args.out).stat().st_size
    print(f"{args.out}  ({size/1024:.0f} KB)")
    for c in cases:
        print(f"  {c['name']:8s} {c['summary']}")


if __name__ == "__main__":
    main()
