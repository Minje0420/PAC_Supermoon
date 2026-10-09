"""통신 HAL 계층과의 경계.

제어 계층은 여기까지만 책임진다. 이 아래(world->base 변환, Capability 확인, IK,
FK + base->world 역변환, EtherCAT/ROS 2 등 통신방식 흡수)는 HAL 계층의 몫이다.
제어 계층은 **월드 좌표계 EEF pose + EEF 동작 신호**만 주고받고, 로봇의 관절도 DOF 도 모른다.

주고받는 것
    제어 -> HAL : send_target(now_ns, pose, eef)   매 틱(1 kHz). 절대 목표 pose.
    HAL -> 제어 : read_state(now_ns) -> RobotState 매 틱. 측정 pose + 외력 + 이상 보고.
    기동 시 1회 : capabilities() -> RobotCapabilities

지켜야 할 것 (구현자 주의)
    * send_target / read_state 는 **블로킹하면 안 된다.** 1 kHz RT 루프 안에서 직접
      호출된다. 소켓 recv 대기나 락 대기가 들어가면 제어주기가 무너진다.
      내부적으로 별도 스레드 + 최신값 버퍼를 두고, 이 둘은 메모리 읽고 쓰기만 해야 한다.
    * RobotState.t_ns 는 **실제로 측정된 시각**이어야 한다. 이 값으로 pose 이력을 만들고
      AI 가 보낸 t_obs(촬영 시각)에 해당하는 pose 를 되찾는다. 여기가 틀어지면
      지연 보정 전체가 틀어진다.
    * 로봇과의 통신이 끊기거나 서보 에러가 나면 ok=False 로 알린다.
      제어 계층이 FAULT 로 전환해 안전하게 멈춘다.

자세한 것은 docs/HAL_INTERFACE.md 참고.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import numpy as np

from ..geometry.se3 import Pose


@dataclass
class RobotState:
    """HAL 이 돌려주는 상태 (FK 를 거쳐 월드 좌표계 EEF pose 로 변환된 것)."""

    t_ns: int = 0  # 측정 시각 (명령 시각이 아님), CLOCK_MONOTONIC
    pose: Pose = field(default_factory=Pose)  # 월드 좌표계 EEF pose
    wrench: np.ndarray = field(default_factory=lambda: np.zeros(6))  # 추정 외력 (없으면 0)
    ok: bool = True  # False 면 제어 계층이 FAULT 로 간다
    note: str = ""  # 이상 사유 (로그/모니터에 표시)


@dataclass
class RobotCapabilities:
    """로봇이 무엇을 할 수 있는지. 기동할 때 한 번 읽어 제어 계층 설정에 반영한다.

    PDF 의 "HAL 에서 인식 가능한 실로봇 - URDF / DOF ... 등 필요한 정보를 담은 json"
    에 해당한다. HAL 구현자가 로봇마다 json 하나를 만들어 두고 읽어 돌려주면 된다.

    제어 계층은 여기 값과 자기 설정 중 **더 보수적인 쪽**을 택한다.
    (config 가 0.5 m/s 라도 로봇이 0.2 m/s 면 0.2 를 쓴다)
    """

    name: str = "unknown"
    dof: int = 0
    control_mode: str = "pose"  # 제어 계층이 내보내는 형식. 지금은 pose 만 지원한다.
    supports_force: bool = False  # RobotState.wrench 가 의미 있는 값인가
    # 맞출 수 있는 자세 자유도
    #   full          : 6D 전부 (6축 이상)
    #   yaw_only      : 툴 축을 수직(아래)으로 고정하고 수직축 회전(yaw)만 자유 (SO-101 같은 5축 + 도포 작업)
    #   position_only : 자세는 맞추지 않는다
    orientation: str = "full"
    # --- 운동 한계 ---
    v_max: float = 0.30  # [m/s]
    a_max: float = 3.0  # [m/s^2]
    w_max: float = 2.0  # [rad/s]
    alpha_max: float = 20.0  # [rad/s^2]
    workspace_min: tuple = (-1.0, -1.0, -0.2)  # 월드 좌표계 [m]
    workspace_max: tuple = (1.0, 1.0, 1.0)
    # --- 인터페이스 ---
    control_period_ns: int = 1_000_000  # HAL 이 감당할 수 있는 최소 주기
    base_frame: str = "world"
    eef_type: str = "binary"  # binary(0/1) | none
    urdf: str = ""  # 참고용 경로/식별자
    extra: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_json(path: str | Path) -> "RobotCapabilities":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return RobotCapabilities.from_dict(data)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "RobotCapabilities":
        fields = RobotCapabilities.__dataclass_fields__
        kwargs = {k: v for k, v in data.items() if k in fields and not k.startswith("_")}
        for key in ("workspace_min", "workspace_max"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        known = set(fields)
        extra = {k: v for k, v in data.items() if k not in known and not k.startswith("_")}
        caps = RobotCapabilities(**kwargs)
        caps.extra.update(extra)
        return caps

    def summary(self) -> str:
        return (f"{self.name} (DOF {self.dof}, {self.control_mode}, "
                f"force {'O' if self.supports_force else 'X'}, 자세 {self.orientation}, "
                f"v<={self.v_max} m/s, w<={self.w_max} rad/s, "
                f"주기 {self.control_period_ns/1e6:.2f} ms)")


class HalClient(ABC):
    @abstractmethod
    def read_state(self, now_ns: int) -> RobotState:
        """측정 상태를 돌려준다. 블로킹 금지 — 최신 버퍼에서 읽기만 할 것."""

    @abstractmethod
    def send_target(self, now_ns: int, pose: Pose, eef: int) -> None:
        """월드 좌표계 절대 목표 pose 와 EEF 신호를 내보낸다. 블로킹 금지."""

    def capabilities(self) -> RobotCapabilities:
        """로봇 사양. 기동 시 한 번 호출된다.

        구현하지 않으면 보수적인 기본값이 쓰인다. 실로봇을 붙일 때는 반드시 채워야
        제어 계층의 속도 한계와 작업공간이 그 로봇에 맞춰진다.
        """
        return RobotCapabilities()

    def close(self) -> None:  # pragma: no cover
        pass
