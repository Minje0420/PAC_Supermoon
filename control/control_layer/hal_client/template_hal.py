"""HAL 구현 스텁 — 실로봇/시뮬레이터를 붙일 때 이 파일을 복사해서 채운다.

    cp template_hal.py my_robot_hal.py

채워야 할 곳은 TODO 세 군데뿐이다.
    1. _connect()      로봇/시뮬레이터에 연결
    2. _poll_once()    로봇에서 상태를 읽어 **월드 좌표계 EEF pose** 로 변환 (FK + base->world)
    3. _write_once()   목표 pose 를 로봇 명령으로 변환해 전송 (world->base + IK)

구조가 왜 이런가
    제어 계층의 1 kHz 루프가 read_state()/send_target() 를 직접 부른다.
    거기서 소켓을 기다리면 제어주기가 무너진다. 그래서
        - I/O 는 전부 백그라운드 스레드(_io_loop)에서 하고
        - read_state()/send_target() 는 최신값 슬롯을 읽고 쓰기만 한다.
    이 뼈대를 그대로 두고 TODO 만 채우면 그 조건이 지켜진다.

이 스텁 자체도 실행은 된다. 연결이 없으므로 ok=False 를 돌려주고,
제어 계층은 (설계대로) FAULT 로 가서 안전하게 멈춘다. 즉 "아직 안 붙은 상태"가
조용히 잘못 도는 대신 분명하게 드러난다.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..geometry.se3 import Pose
from .base import HalClient, RobotCapabilities, RobotState

NS = 1e-9


class TemplateHal(HalClient):
    def __init__(
        self,
        caps_json: str | Path | None = None,
        io_hz: float = 1000.0,
        connect_timeout_s: float = 2.0,
    ) -> None:
        # 로봇 사양은 json 파일로 둔다 (config/robot/*.json). 코드를 고치지 않고 로봇을 바꾼다.
        self._caps = RobotCapabilities.from_json(caps_json) if caps_json else RobotCapabilities()
        self._io_period = 1.0 / io_hz
        self._connect_timeout_s = connect_timeout_s

        # --- RT 루프와 I/O 스레드가 주고받는 최신값 슬롯 ---
        # 파이썬에서는 참조 대입이 원자적이라 락 없이 최신값 교환이 된다.
        # C++ 로 포팅하면 std::atomic 또는 더블 버퍼로 바꾼다.
        self._state: RobotState = RobotState(ok=False, note="not_connected")
        self._cmd: Optional[tuple[Pose, int]] = None
        self._cmd_seq = 0
        self._sent_seq = -1

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._connected = False

    # ==================================================================
    # 제어 계층이 부르는 3개 (블로킹 금지)
    # ==================================================================
    def capabilities(self) -> RobotCapabilities:
        return self._caps

    def read_state(self, now_ns: int) -> RobotState:
        return self._state  # 슬롯 읽기만 한다

    def send_target(self, now_ns: int, pose: Pose, eef: int) -> None:
        self._cmd = (pose, int(eef))  # 슬롯 덮어쓰기만 한다 (최신 명령만 의미가 있다)
        self._cmd_seq += 1

    # ==================================================================
    # 백그라운드 I/O
    # ==================================================================
    def start(self) -> None:
        self._thread = threading.Thread(target=self._io_loop, daemon=True, name="hal-io")
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        self._disconnect()

    def _io_loop(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            if not self._connected:
                self._connected = self._connect()
                if not self._connected:
                    self._state = RobotState(t_ns=time.monotonic_ns(), pose=self._state.pose,
                                             ok=False, note="connect_failed")
                    time.sleep(0.2)
                    continue
            try:
                self._poll_once()
                cmd = self._cmd
                if cmd is not None and self._cmd_seq != self._sent_seq:
                    self._write_once(cmd[0], cmd[1])
                    self._sent_seq = self._cmd_seq
            except Exception as e:  # 통신 예외는 ok=False 로 올린다
                self._connected = False
                self._state = RobotState(t_ns=time.monotonic_ns(), pose=self._state.pose,
                                         ok=False, note=f"io_error:{type(e).__name__}")
            next_t += self._io_period
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.monotonic()

    # ==================================================================
    # TODO 1 — 연결
    # ==================================================================
    def _connect(self) -> bool:
        """로봇/시뮬레이터에 연결한다. 성공하면 True.

        예) EtherCAT 마스터 기동, ROS 2 노드/토픽 준비, 시뮬레이터 소켓 접속.
        """
        return False  # TODO: 실제 연결로 교체

    def _disconnect(self) -> None:
        self._connected = False  # TODO: 자원 해제

    # ==================================================================
    # TODO 2 — 상태 읽기 (로봇 -> 제어 계층)
    # ==================================================================
    def _poll_once(self) -> None:
        """로봇 상태를 읽어 self._state 를 갱신한다.

        해야 할 일
            - 관절각을 읽고 **FK** 로 EEF pose 를 구한다
            - robot base -> world 로 좌표 변환한다 (base_frame 이 world 가 아니면)
            - t_ns 는 **측정 시각**을 넣는다. 이 값으로 제어 계층이 pose 이력을 만들고
              AI 의 t_obs(촬영 시각)에 해당하는 pose 를 되찾는다.
            - 힘 센서가 있으면 wrench 를 월드 기준 [fx,fy,fz,tx,ty,tz] 로 채운다.
              없으면 0 으로 두고 capabilities().supports_force=False 로 둔다.
        """
        # TODO: 실제 읽기로 교체
        self._state = RobotState(
            t_ns=time.monotonic_ns(),
            pose=Pose(),                # <- FK 결과 (월드 좌표계)
            wrench=np.zeros(6),
            ok=False,
            note="not_implemented",
        )

    # ==================================================================
    # TODO 3 — 명령 쓰기 (제어 계층 -> 로봇)
    # ==================================================================
    def _write_once(self, pose: Pose, eef: int) -> None:
        """목표 pose 를 로봇 명령으로 바꿔 보낸다.

        받는 값
            pose : **월드 좌표계 절대 목표 EEF pose** (delta 가 아니다)
                   pose.p = [x, y, z] m,  pose.q = [qx, qy, qz, qw] 정규화됨
            eef  : 0/1 (펌프/그리퍼)

        해야 할 일
            - world -> robot base 좌표 변환
            - **IK** 로 관절 목표를 구한다 (로봇이 pose 명령을 직접 받으면 생략)
            - 해가 없거나 특이점이면 그냥 무시하지 말고 ok=False + note 로 알린다.
              제어 계층이 FAULT 로 안전하게 멈춘다.
            - eef 는 펌프/그리퍼 IO 로 내보낸다.

        믿어도 되는 것 (제어 계층이 보장한다)
            - 매 틱 빠짐없이 들어온다. AI 가 끊겨도 마지막 값이 계속 들어온다.
            - 위치/속도가 연속이고 capabilities() 의 속도·가속도 한계 안이다.
            - 작업공간 안이고 NaN 이 없다.
            - 누적 상태가 없다. 한 틱 놓쳐도 다음 값만 쓰면 된다.
        """
        # TODO: 실제 전송으로 교체
        raise NotImplementedError("TemplateHal._write_once")


# ----------------------------------------------------------------------
def example_caps_json() -> str:
    """config/robot/<이름>.json 예시. 이 내용을 파일로 저장해 쓰면 된다."""
    return """{
  "name": "so101-leader",
  "dof": 6,
  "control_mode": "pose",
  "supports_force": false,
  "orientation": "yaw_only",
  "v_max": 0.15,
  "a_max": 1.5,
  "w_max": 1.5,
  "alpha_max": 10.0,
  "workspace_min": [-0.30, -0.30, 0.0],
  "workspace_max": [ 0.30,  0.30, 0.35],
  "control_period_ns": 2000000,
  "base_frame": "world",
  "eef_type": "binary",
  "urdf": "so101/so101.urdf"
}"""
