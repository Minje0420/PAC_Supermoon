"""성능 측정 수집기 (미션 요구사항 ⑤).

측정 항목
    1. 제어주기와 지터      : 깨어난 시각 간격 - 목표 주기.  목표 1 kHz, ±100 us
    2. 틱 연산시간          : 한 틱에서 실제로 계산에 쓴 시간 (여유가 얼마나 남는지)
    3. AI 추론시간          : t_obs(이미지 촬영) -> t_recv(청크 도착)
    4. AI 추론 주기         : 연속된 t_obs 간격
    5. 제어 반영 지연       : t_recv -> t_apply(그 청크가 실제로 명령에 반영되기 시작한 시각)
    6. End-to-End 지연      : t_obs -> t_apply  ( = 3 + 5 )
    7. 모드별 체류 시간     : 정상/지연/단절 조건에서 시스템이 어떻게 동작했는지
    8. 예외 카운트          : 거부 사유별, 누락, 덮어써서 버린 청크

용어
    t_obs   AI 가 본 이미지의 촬영 시각 (추론 시작)
    t_recv  제어 계층 수신 시각
    t_apply 그 청크의 궤적으로 실제 전환한 시각.
            '반영'은 도착이 아니라 전환 시점이다. 약속(commit) 구간이 남아 있으면
            일부러 기다렸다가 전환하므로 그 대기도 반영 지연에 포함된다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

from ..protocol.messages import ControlMode
from .samples import Samples

NS_TO_US = 1e-3
NS_TO_MS = 1e-6


@dataclass
class MetricsConfig:
    period_ns: int = 1_000_000
    jitter_target_us: float = 100.0  # 미션 목표: ±100 us
    capacity: int = 600_000
    live_window: int = 2000  # 화면 표시용 최근 표본 수


class MetricsCollector:
    def __init__(self, cfg: Optional[MetricsConfig] = None) -> None:
        self.cfg = cfg or MetricsConfig()
        c = self.cfg.capacity
        self.cycle_us = Samples("제어주기 지터", "us", c)      # (실제 간격 - 목표 주기)
        self.period_us = Samples("제어주기", "us", c)          # 실제 간격
        self.compute_us = Samples("틱 연산시간", "us", c)
        self.infer_ms = Samples("AI 추론시간", "ms", 20_000)
        self.infer_period_ms = Samples("AI 추론주기", "ms", 20_000)
        self.apply_ms = Samples("제어 반영 지연", "ms", 20_000)
        self.e2e_ms = Samples("End-to-End 지연", "ms", 20_000)

        self.mode_time_s: Dict[int, float] = {int(m): 0.0 for m in ControlMode}
        self.events: Dict[str, int] = {}
        self._prev_wake_ns: Optional[int] = None
        self._prev_t_obs_ns: Optional[int] = None
        self._t_start_ns: Optional[int] = None
        self._t_last_ns: Optional[int] = None
        self.overruns = 0

    # ------------------------------------------------------------------
    def note_cycle(self, wake_ns: int) -> None:
        """루프가 깨어날 때마다. 목표 주기와의 차이가 지터다."""
        if self._t_start_ns is None:
            self._t_start_ns = wake_ns
        self._t_last_ns = wake_ns
        if self._prev_wake_ns is not None:
            d = wake_ns - self._prev_wake_ns
            self.period_us.add(d * NS_TO_US)
            self.cycle_us.add((d - self.cfg.period_ns) * NS_TO_US)
            if d > 2 * self.cfg.period_ns:
                self.overruns += 1
        self._prev_wake_ns = wake_ns

    def note_compute(self, dur_ns: int) -> None:
        self.compute_us.add(dur_ns * NS_TO_US)

    def note_mode(self, mode: int, dt_s: float) -> None:
        self.mode_time_s[int(mode)] = self.mode_time_s.get(int(mode), 0.0) + dt_s

    def note_event(self, name: str, n: int = 1) -> None:
        if name:
            self.events[name] = self.events.get(name, 0) + n

    # ------------------------------------------------------------------
    def note_chunk_arrival(self, t_obs_ns: int, t_recv_ns: int) -> None:
        self.infer_ms.add((t_recv_ns - t_obs_ns) * NS_TO_MS)
        if self._prev_t_obs_ns is not None and t_obs_ns > self._prev_t_obs_ns:
            self.infer_period_ms.add((t_obs_ns - self._prev_t_obs_ns) * NS_TO_MS)
        self._prev_t_obs_ns = t_obs_ns

    def note_apply(self, t_obs_ns: int, t_recv_ns: int, t_apply_ns: int) -> None:
        """청크의 궤적으로 실제 전환한 순간."""
        self.apply_ms.add((t_apply_ns - t_recv_ns) * NS_TO_MS)
        self.e2e_ms.add((t_apply_ns - t_obs_ns) * NS_TO_MS)

    # ------------------------------------------------------------------
    @property
    def duration_s(self) -> float:
        if self._t_start_ns is None or self._t_last_ns is None:
            return 0.0
        return (self._t_last_ns - self._t_start_ns) * 1e-9

    def live(self) -> dict:
        """모니터 화면용 요약 (최근 구간만)."""
        w = self.cfg.live_window
        cyc = self.cycle_us.summary(last=w)
        return {
            "cycle_p95_us": round(cyc.get("p95", 0.0), 1),
            "cycle_max_us": round(max(abs(cyc.get("min", 0.0)), abs(cyc.get("max", 0.0))), 1),
            "cycle_in_target_pct": round(self.cycle_us.within(self.cfg.jitter_target_us, last=w), 1),
            "compute_p95_us": round(self.compute_us.summary(last=w).get("p95", 0.0), 1),
            "infer_p50_ms": round(self.infer_ms.summary(last=200).get("p50", 0.0), 1),
            "e2e_p50_ms": round(self.e2e_ms.summary(last=200).get("p50", 0.0), 1),
            "e2e_p95_ms": round(self.e2e_ms.summary(last=200).get("p95", 0.0), 1),
            "apply_p50_ms": round(self.apply_ms.summary(last=200).get("p50", 0.0), 1),
            "overruns": self.overruns,
        }

    def summary(self) -> dict:
        total = sum(self.mode_time_s.values()) or 1.0
        return {
            "duration_s": round(self.duration_s, 2),
            "target_hz": round(1e9 / self.cfg.period_ns, 1),
            "jitter_target_us": self.cfg.jitter_target_us,
            "cycle_jitter_us": self.cycle_us.summary(extra_pct=(1, 99.9)),
            "cycle_in_target_pct": round(self.cycle_us.within(self.cfg.jitter_target_us), 2),
            "period_us": self.period_us.summary(),
            "compute_us": self.compute_us.summary(extra_pct=(99.9,)),
            "overruns": self.overruns,
            "infer_ms": self.infer_ms.summary(),
            "infer_period_ms": self.infer_period_ms.summary(),
            "apply_ms": self.apply_ms.summary(),
            "e2e_ms": self.e2e_ms.summary(),
            "mode_pct": {ControlMode(k).name: round(v / total * 100, 2) for k, v in self.mode_time_s.items() if v > 0},
            "events": dict(self.events),
        }


class Stopwatch:
    """틱 연산시간 측정용 컨텍스트 매니저."""

    __slots__ = ("_t0", "_out")

    def __init__(self, collector: MetricsCollector) -> None:
        self._out = collector

    def __enter__(self) -> "Stopwatch":
        self._t0 = time.perf_counter_ns()
        return self

    def __exit__(self, *exc) -> None:
        self._out.note_compute(time.perf_counter_ns() - self._t0)
