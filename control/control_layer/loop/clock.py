"""1kHz 주기 클럭.

- 절대 시각(다음 deadline) 기준으로 재운다. 누적 드리프트가 생기지 않는다.
- 마지막 구간은 짧게 busy-wait 해서 sleep 오차를 줄인다.
- 주기를 놓친 횟수(overrun)와 지터를 통계로 남긴다. 실기에서 먼저 봐야 할 숫자다.

SCHED_FIFO 는 권한이 필요하다 (sudo 또는 rtprio 설정).
    sudo setcap cap_sys_nice+ep $(readlink -f .venv/bin/python)
없으면 그냥 일반 스케줄러로 돈다 (프로토타입 검증에는 충분).

파이썬으로 1ms 를 완벽히 지키기는 어렵다. 규약과 알고리즘을 검증하는 용도로 쓰고,
실기 투입 시에는 이 루프만 C++ 로 포팅하는 것을 전제로 한다.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class ClockStats:
    ticks: int = 0
    overruns: int = 0
    max_jitter_ns: int = 0
    mean_jitter_ns: float = 0.0

    def note(self, jitter_ns: int, overrun: bool) -> None:
        self.ticks += 1
        self.overruns += int(overrun)
        self.max_jitter_ns = max(self.max_jitter_ns, abs(jitter_ns))
        self.mean_jitter_ns += (abs(jitter_ns) - self.mean_jitter_ns) / self.ticks


def try_set_realtime(priority: int = 80) -> bool:
    """SCHED_FIFO 설정 시도. 실패해도 조용히 False."""
    try:
        param = os.sched_param(priority)
        os.sched_setscheduler(0, os.SCHED_FIFO, param)
        return True
    except (PermissionError, OSError, AttributeError):
        return False


class RTClock:
    def __init__(self, period_ns: int = 1_000_000, busy_wait_ns: int = 200_000) -> None:
        self.period_ns = period_ns
        self.busy_wait_ns = busy_wait_ns
        self.stats = ClockStats()
        self._next_ns = 0

    def start(self) -> int:
        self._next_ns = time.monotonic_ns() + self.period_ns
        return time.monotonic_ns()

    def wait_next(self) -> int:
        """다음 주기까지 대기하고 현재 시각을 돌려준다."""
        target = self._next_ns
        now = time.monotonic_ns()
        remain = target - now
        if remain > self.busy_wait_ns:
            time.sleep((remain - self.busy_wait_ns) * 1e-9)
        while time.monotonic_ns() < target:
            pass
        now = time.monotonic_ns()
        jitter = now - target
        overrun = jitter > self.period_ns
        self.stats.note(jitter, overrun)
        if overrun:
            # 크게 밀렸으면 따라잡기를 포기하고 기준을 현재로 다시 잡는다
            self._next_ns = now + self.period_ns
        else:
            self._next_ns = target + self.period_ns
        return now

    @property
    def period_s(self) -> float:
        return self.period_ns * 1e-9

    def report(self) -> str:
        s = self.stats
        return (
            f"ticks={s.ticks} overrun={s.overruns} "
            f"jitter(mean/max)={s.mean_jitter_ns/1e3:.1f}/{s.max_jitter_ns/1e3:.1f} us"
        )


class SimClock:
    """가상 시간 클럭 (테스트/데모용). 실제로 기다리지 않는다."""

    def __init__(self, period_ns: int = 1_000_000, t0_ns: int = 1_000_000_000) -> None:
        self.period_ns = period_ns
        self.now_ns = t0_ns
        self.stats = ClockStats()

    def start(self) -> int:
        return self.now_ns

    def wait_next(self) -> int:
        self.now_ns += self.period_ns
        self.stats.note(0, False)
        return self.now_ns

    @property
    def period_s(self) -> float:
        return self.period_ns * 1e-9

    def report(self) -> str:
        return f"sim ticks={self.stats.ticks}"


def now_ns() -> int:
    return time.monotonic_ns()


def to_ms(ns: float | int) -> float:
    return float(ns) * 1e-6


def percentile_us(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=float), q) * 1e-3)
