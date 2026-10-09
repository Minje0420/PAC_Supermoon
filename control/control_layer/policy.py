"""청크 해석 정책.

"오래된 명령을 어떻게 해석할 것인가"는 task 마다 다르고, 제어 계층이 스스로 알 수 없다.
그래서 **메커니즘은 제어 계층에, 해석 정책은 task json 에** 둔다.
AI 계층은 청크에 policy_id 만 실어 보낸다.

    world_fixed   : 대상이 월드에 고정된 작업 (용접선 추종, 도포).
                    절대 목표가 여전히 유효하므로 오프셋을 0 으로 수렴시킨다.
    body_relative : 궤적의 '모양'만 의미가 있는 상대 동작 (밀기, 흔들기).
                    오프셋을 유지한다(shift).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


@dataclass
class ChunkPolicy:
    policy_id: int = 0
    name: str = "default"
    target_frame: str = "world_fixed"  # world_fixed | body_relative

    # 시간 정렬 방식
    #   skip    : 궤적을 절대 시각에 맞춘다. 지연된 만큼 앞 스텝을 건너뛴다.
    #             대상이 월드에 고정된 작업 -> '언제 어디에 있어야 하는가'가 정해져 있다.
    #   restart : 건너뛰지 않고 지금 pose 에서 궤적 전체를 처음부터 실행한다.
    #             상대 동작 -> '어떤 모양으로 움직이는가'만 의미가 있으므로 잘라먹으면 안 된다.
    time_align: str = "skip"  # skip | restart

    # --- 유효성 / 범위 / 시간 검증 ---
    max_age_ms: float = 300.0  # t_obs 로부터 이만큼 지난 청크는 폐기
    min_remaining_steps: int = 2  # 건너뛰고 남는 스텝이 이보다 적으면 폐기
    max_step_pos_m: float = 0.008  # 스텝당 위치 변화 한계 (리미터 v_max * dt 이하로)
    max_step_rot_rad: float = 0.06  # 스텝당 회전 한계 (리미터 w_max * dt 이하로)
    dt_min_ms: float = 5.0
    dt_max_ms: float = 200.0
    workspace_min: tuple = (-1.0, -1.0, -0.2)
    workspace_max: tuple = (1.0, 1.0, 1.0)

    # --- 전환 간극 처리 ---
    gap_small_m: float = 0.002  # 이보다 작으면 그냥 블렌딩
    gap_reject_m: float = 0.015  # 이보다 크면 청크 거부
    gap_reject_rad: float = 0.5
    reanchor: str = "offset_decay"  # offset_decay | shift | reject
    decay_tau_ms: float = 150.0
    max_corr_speed: float = 0.25  # 오프셋 보정이 더할 수 있는 최대 속도 [m/s]
    max_corr_ang_speed: float = 1.5  # [rad/s]

    # --- 약속(commit)이 깨졌을 때 ---
    on_broken_commit: str = "reanchor"  # reanchor | reject

    # --- 안전 ---
    safe_eef: int = 0  # HOLD/FAULT 에서 강제할 EEF 신호 (펌프 OFF)

    @property
    def restart_from_now(self) -> bool:
        """건너뛰지 않고 현재 pose 에서 다시 시작해야 하는가."""
        return self.time_align == "restart" or self.target_frame == "body_relative"

    @property
    def blend_mode(self) -> str:
        """전환 오프셋을 어떻게 처리할지.

        주의: body_relative 라고 shift 를 쓰면 안 된다. restart_from_now 로 anchor 가
        이미 현재 pose 라서 위치 오프셋은 0 이고, 남는 것은 **속도 불연속**뿐이다.
        offset_decay 는 그 속도 불연속까지 흡수해준다 (e0=0, de0!=0).
        shift 는 '위치 오프셋을 영구히 남긴다'는 뜻이므로 별도 선언이 있을 때만 쓴다.
        """
        if self.reanchor in ("shift", "hard"):
            return self.reanchor
        return "offset_decay"


@dataclass
class PolicyTable:
    policies: Dict[int, ChunkPolicy] = field(default_factory=dict)

    def get(self, policy_id: int) -> ChunkPolicy:
        if policy_id in self.policies:
            return self.policies[policy_id]
        # 선언되지 않은 정책은 가장 보수적인 기본값으로 처리한다
        return self.policies.get(0, ChunkPolicy())

    @staticmethod
    def load(path: str | Path) -> "PolicyTable":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        table = PolicyTable()
        for entry in data.get("policies", []):
            kwargs = {k: v for k, v in entry.items() if k in ChunkPolicy.__dataclass_fields__}
            if "workspace_min" in kwargs:
                kwargs["workspace_min"] = tuple(kwargs["workspace_min"])
            if "workspace_max" in kwargs:
                kwargs["workspace_max"] = tuple(kwargs["workspace_max"])
            pol = ChunkPolicy(**kwargs)
            table.policies[pol.policy_id] = pol
        if not table.policies:
            table.policies[0] = ChunkPolicy()
        return table
