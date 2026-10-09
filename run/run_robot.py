#!/usr/bin/env python
"""로봇 쪽 실행기: 제어 계층(control/control_layer) + HAL 을 띄우고 AI 노드와 ZeroMQ 로 연결한다.

    ai_client/ai_node.py ──ActionChunk── ipc:///tmp/pac_action ──▶ 이 프로세스(제어 루프 ─▶ HAL ─▶ 로봇/시뮬)
                          ◀─StateSnapshot─ ipc:///tmp/pac_snapshot ◀─┘

PAC_hal control/tools/run_live.py 와 같은 제어 루프(Python 기준 구현, rt_loop.py)를 쓰되
  (1) 가짜 AI 대신 외부 AI 노드의 청크를 받고, (2) 스냅샷을 AI 노드로 발행하고, (3) HAL 을 고를 수 있다.

HAL (--hal)
  sim          : 제어 계층 SimHal (점 하나짜리 가짜 로봇, 카메라 없음) — 배관 점검
  piper-sim    : MuJoCo Piper 부스 (sim/piper_sim_hal.py). 손목·고정 카메라를 ZeroMQ 로 흘려보낸다
                 (ai_node --camera zmq --overview-camera zmq). 종료할 때 선 따라 그리기를 채점한다
  piper-fake   : C++ PiperHal + 가짜 관절 버스 (hal/bindings 빌드 필요) — 실물과 같은 HAL 코드, 모터 없음
  piper-can    : C++ PiperHal + 실제 CAN (can0). **실물 로봇이 움직인다**
  so-arm-fake  : C++ SoArmHal + 가짜 버스 (SO-101 실물 버스는 아직 없음)

C++ HAL(piper-fake/piper-can)은 start 할 때 home 자세(그리기 자세)로 관절 공간에서 천천히 이동하고, 도착한 뒤에야
제어 루프와 스냅샷 발행을 시작한다(AI 노드는 스냅샷이 와야 추론한다). home 은 기본으로 학습 데이터 시연의 시작
위치(hal/config/<로봇>.json 의 home_flange, 플랜지 기준)이고 --home ready 면 json 의 ready_point(TCP 기준)다. 실물은 처음에 hal/cpp/build/piper_can_probe 로 읽기만 해서 각도·부호를 먼저 확인할 것.

예
  python run/run_robot.py --hal piper-sim --scene curve --variant 1 --duration 60
  python run/run_robot.py --hal piper-can --duration 30      # 확인 질문에 yes
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "control"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hal" / "bindings"))

from control_layer.geometry.se3 import Pose  # noqa: E402
from control_layer.hal_client.base import HalClient, RobotCapabilities, RobotState  # noqa: E402
from control_layer.ingest.receive_buffer import ChunkReceiveBuffer  # noqa: E402
from control_layer.loop.clock import RTClock, try_set_realtime  # noqa: E402
from control_layer.loop.rt_loop import ControlLoop, LoopConfig  # noqa: E402
from control_layer.policy import PolicyTable  # noqa: E402
from control_layer.transport.zmq_transport import ZmqPublisher, ZmqReceiver  # noqa: E402


class NativeHal(HalClient):
    """hal/bindings/pac_hal_native (C++ PiperHal / SoArmHal) -> 제어 계층 HalClient."""

    def __init__(self, kind: str, caps_dict: dict, can_if: str = "can0") -> None:
        import pac_hal_native as native

        self.caps_dict = caps_dict
        self._caps = RobotCapabilities.from_dict(self.caps_dict)
        if kind == "piper-fake":
            self.hal = native.PiperHal(bus="sim", caps=self.caps_dict, params=self.caps_dict)
        elif kind == "piper-can":
            self.hal = native.PiperHal(bus="can", caps=self.caps_dict, params=self.caps_dict,
                                       can_if=self.caps_dict.get("can_interface", can_if))
        elif kind == "so-arm-fake":
            self.hal = native.SoArmHal(caps=self.caps_dict, params=self.caps_dict)
        else:
            raise ValueError(kind)

    def start(self) -> None:
        self.hal.start()

    def capabilities(self) -> RobotCapabilities:
        return self._caps

    def read_state(self, now_ns: int) -> RobotState:
        t, p, q, ok, note = self.hal.read_state(now_ns)
        return RobotState(t_ns=int(t), pose=Pose(np.asarray(p), np.asarray(q)), ok=bool(ok), note=note)

    def send_target(self, now_ns: int, pose: Pose, eef: int) -> None:
        self.hal.send_target(now_ns, [float(v) for v in pose.p], [float(v) for v in pose.q], int(eef))

    def close(self) -> None:
        self.hal.stop()


def home_ready_point(caps: dict, home: str) -> list[float]:
    """기동 시 갈 TCP 점. home="data" 면 학습 데이터 시작 위치(플랜지)를 그리기 자세(yaw 0)의 TCP 점으로 바꾼다."""
    if home == "data" and "home_flange" in caps:
        from ai_client.frame_adapter import PiperTcpToFlange

        # 그리기 자세(TCP 단위 쿼터니언)에서 플랜지 = TCP * T_tcp_flange -> TCP 위치 = 플랜지 위치 - T_tcp_flange 의 이동
        tcp = np.asarray(caps["home_flange"], float) - PiperTcpToFlange().T_tcp_flange[:3, 3]
        return [float(v) for v in tcp]
    return list(caps.get("ready_point", [0.30, 0.0, 0.02]))


def make_hal(args) -> HalClient:
    caps = json.loads(Path(args.robot_config).read_text(encoding="utf-8"))
    caps["ready_point"] = home_ready_point(caps, args.home)
    print(f"[robot] home({args.home}) TCP = ({caps['ready_point'][0]:.3f}, {caps['ready_point'][1]:.3f}, "
          f"{caps['ready_point'][2]:.3f})", flush=True)
    if args.hal == "sim":
        from control_layer.hal_client.sim_hal import SimHal, SimParams

        hal = SimHal(Pose(np.asarray(caps.get("ready_point", [0.3, 0.0, 0.02]), float)),
                     SimParams(delay_ms=5.0, tau_s=0.02, noise_m=0.0002))
        hal.start = lambda: None
        return hal
    if args.hal == "piper-sim":
        from sim.piper_booth import Booth
        from sim.piper_sim_hal import PiperSimHal

        booth = Booth.from_seed(args.scene, args.variant, float(caps.get("paper_z", -0.008)), args.booth_seed)
        hal = PiperSimHal(booth, Path(args.robot_config), publish_cameras=not args.no_cameras,
                          score_out=Path(args.score_out) if args.score_out else None)
        hal.caps_dict["ready_point"] = caps["ready_point"]
        return hal
    if args.hal == "piper-can" and not args.yes:
        print("\n[robot] *** 실물 Piper 가 움직입니다 ***")
        print("  - 작업공간을 비우고, 비상정지/전원 차단을 바로 할 수 있게 준비하세요.")
        print("  - 시작하면 home 자세로 관절 공간에서 천천히 이동합니다.")
        print("  - 처음이면 hal/cpp/build/piper_can_probe 로 각도·부호를 먼저 확인하세요.")
        if input("  계속하려면 'yes' 입력: ").strip().lower() != "yes":
            raise SystemExit("취소")
    return NativeHal(args.hal, caps)


def main() -> None:
    ap = argparse.ArgumentParser(description="제어 계층 + HAL 실행기")
    ap.add_argument("--hal", choices=["sim", "piper-sim", "piper-fake", "piper-can", "so-arm-fake"], default="piper-sim")
    ap.add_argument("--robot-config", default=None,
                    help="로봇 사양 json (기본: piper-sim -> hal/config/piper_sim.json, 그 외 piper -> piper.json, so-arm -> so_arm.json)")
    ap.add_argument("--hz", type=float, default=500.0, help="제어 루프 주파수 (Python 기준 구현이라 500 Hz 권장)")
    ap.add_argument("--action-endpoint", default="ipc:///tmp/pac_action", help="AI 노드 청크 수신 (AI 가 bind)")
    ap.add_argument("--snapshot-endpoint", default="ipc:///tmp/pac_snapshot", help="AI 노드로 스냅샷 발행 (여기서 bind)")
    ap.add_argument("--ee-endpoint", default="ipc:///tmp/pac_ee", help="모니터(control/tools/ee_monitor.py)용 EE pose")
    ap.add_argument("--duration", type=float, default=0.0, help="0 이면 Ctrl-C 까지")
    ap.add_argument("--rt", action="store_true", help="SCHED_FIFO 시도 (권한 필요)")
    ap.add_argument("--yes", action="store_true", help="piper-can 확인 질문 생략")
    ap.add_argument("--home", choices=["data", "ready"], default="data",
                    help="기동 시 갈 자세: data = 학습 데이터 시작 위치(json home_flange), ready = json ready_point")
    # piper-sim
    ap.add_argument("--scene", default="straight", help="piper-sim 선 모양 (straight curve sharp_curve corner branch dashed)")
    ap.add_argument("--variant", type=int, default=0)
    ap.add_argument("--booth-seed", type=int, default=None, help="부스(용지 위치·카메라·밝기) 무작위 시드. 없으면 공칭값")
    ap.add_argument("--no-cameras", action="store_true")
    ap.add_argument("--score-out", default=None, help="piper-sim 채점 결과 json 경로")
    args = ap.parse_args()
    if args.robot_config is None:
        name = "so_arm.json" if args.hal.startswith("so-arm") else "piper_sim.json" if args.hal == "piper-sim" else "piper.json"
        args.robot_config = str(ROOT / "hal" / "config" / name)

    period_ns = int(1e9 / args.hz)
    policies = PolicyTable.load(ROOT / "control" / "config" / "chunk_policy.json")
    hal = make_hal(args)
    print(f"[robot] HAL={args.hal} ({Path(args.robot_config).name}) 시작 중...", flush=True)
    hal.start()
    print(f"[robot] {hal.capabilities().summary()}", flush=True)

    ingest = ChunkReceiveBuffer(ZmqReceiver(args.action_endpoint, bind=False), policies)
    ingest.start()
    snap_tx = ZmqPublisher(args.snapshot_endpoint, bind=True, conflate=True)
    ee_tx = ZmqPublisher(args.ee_endpoint, bind=True, conflate=False)
    cfg = LoopConfig(period_ns=period_ns, monitor_decim=max(1, int(args.hz / 50)))
    loop = ControlLoop(hal, ingest, policies, cfg, monitor_publisher=None, snapshot_publisher=snap_tx)
    loop.monitor_tx = ee_tx

    clock = RTClock(period_ns=period_ns)
    if args.rt:
        print("[robot] SCHED_FIFO:", "성공" if try_set_realtime(80) else "실패(권한 없음, 일반 스케줄러로 진행)")
    print(f"[robot] 제어 루프 {args.hz:.0f} Hz · 청크 <- {args.action_endpoint} · 스냅샷 -> {args.snapshot_endpoint}")
    print("[robot] AI 노드: python -m ai_client.ai_node --policy-server tcp://<서버>:5560 ... (README 참고)")
    print("[robot] Ctrl-C 로 종료\n", flush=True)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    now = clock.start()
    loop.setup(now)
    t_begin = time.monotonic()
    t_report = t_begin
    try:
        while not stop["flag"]:
            now = clock.wait_next()
            loop.tick(now)
            if args.duration > 0 and (time.monotonic() - t_begin) > args.duration:
                break
            if time.monotonic() - t_report > 5.0:
                t_report = time.monotonic()
                st = hal.read_state(now)
                print(f"[robot] t={t_report - t_begin:5.1f}s mode={loop.mode.mode.name} "
                      f"tcp=({st.pose.p[0]:.3f},{st.pose.p[1]:.3f},{st.pose.p[2]:.3f}) ok={st.ok} {st.note}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        ingest.stop()
        snap_tx.close()
        ee_tx.close()
        hal.close()
        print("\n[robot] 클럭:", clock.report())
        print(loop.report())


if __name__ == "__main__":
    main()
