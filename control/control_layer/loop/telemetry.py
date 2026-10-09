"""틱 로그 (CSV) + 요약 통계.

시연/튜닝에서 봐야 할 것들을 한 줄씩 남긴다.
    - 명령 pose, 측정 pose, 추적 오차(보정 오차)
    - 블렌딩 오프셋 크기 (전환이 얼마나 부드럽게 흡수됐는지)
    - 재생 배율 (감속이 언제 걸렸는지)
    - 모드, 남은 재생 시간
지연 보정을 켰을 때와 껐을 때의 추적 오차 비교 그래프가 그대로 시연 자료가 된다.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List, Optional

import numpy as np


@dataclass
class TickLog:
    t_ns: int = 0
    mode: int = 0
    rate: float = 0.0
    remaining_s: float = 0.0
    # 최종 명령 pose (필터/Admittance/리미터를 모두 거친 것)
    cmd_x: float = 0.0
    cmd_y: float = 0.0
    cmd_z: float = 0.0
    cmd_rx: float = 0.0  # 자세 = 회전 벡터 [rad]
    cmd_ry: float = 0.0
    cmd_rz: float = 0.0
    # 블렌딩 전 궤적 목표 (AI 가 의도한 절대 목표)
    tgt_x: float = 0.0
    tgt_y: float = 0.0
    tgt_z: float = 0.0
    tgt_rz: float = 0.0
    # 측정 pose (HAL/FK 결과)
    meas_x: float = 0.0
    meas_y: float = 0.0
    meas_z: float = 0.0
    meas_rx: float = 0.0
    meas_ry: float = 0.0
    meas_rz: float = 0.0
    track_err_m: float = 0.0  # |명령 - 측정|  (보정 오차)
    offset_m: float = 0.0  # 블렌딩 오프셋 크기
    offset_rad: float = 0.0
    eef: int = 0
    seq_id: int = 0
    switched: int = 0
    event: str = ""


class TelemetryLog:
    def __init__(self, capacity: int = 200_000) -> None:
        self.rows: List[TickLog] = []
        self.capacity = capacity

    def add(self, row: TickLog) -> None:
        if len(self.rows) < self.capacity:
            self.rows.append(row)

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        names = [f.name for f in fields(TickLog)]
        with path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=names)
            writer.writeheader()
            for row in self.rows:
                writer.writerow(asdict(row))
        return path

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        if not self.rows:
            return {}
        err = np.array([r.track_err_m for r in self.rows])
        off = np.array([r.offset_m for r in self.rows])
        rate = np.array([r.rate for r in self.rows])
        return {
            "ticks": len(self.rows),
            "track_err_mean_mm": float(err.mean() * 1e3),
            "track_err_p95_mm": float(np.percentile(err, 95) * 1e3),
            "track_err_max_mm": float(err.max() * 1e3),
            "offset_max_mm": float(off.max() * 1e3),
            "rate_min": float(rate.min()),
            "switches": int(sum(r.switched for r in self.rows)),
        }
