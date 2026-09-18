"""측정 표본 링버퍼.

제어 루프 안에서 부르므로 기록은 O(1) 이어야 한다. 퍼센타일은 필요할 때만 계산한다.
    - full : 전체 구간 요약(최종 리포트)용. 용량을 넘으면 가장 오래된 것을 덮어쓴다.
    - live : 화면 표시용으로 최근 N 개만 본다 (퍼센타일 계산 비용을 낮춘다).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


class Samples:
    __slots__ = ("_buf", "_n", "_i", "cap", "name", "unit")

    def __init__(self, name: str, unit: str = "us", capacity: int = 600_000) -> None:
        self.name = name
        self.unit = unit
        self.cap = capacity
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._n = 0
        self._i = 0

    def add(self, v: float) -> None:
        self._buf[self._i] = v
        self._i = (self._i + 1) % self.cap
        self._n += 1

    def __len__(self) -> int:
        return min(self._n, self.cap)

    def values(self, last: int | None = None) -> np.ndarray:
        n = len(self)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        if self._n <= self.cap:
            arr = self._buf[:n]
        else:
            arr = np.concatenate([self._buf[self._i:], self._buf[: self._i]])
        if last is not None and last < arr.size:
            arr = arr[-last:]
        return arr

    def summary(self, last: int | None = None, extra_pct: tuple = ()) -> Dict[str, float]:
        a = self.values(last)
        if a.size == 0:
            return {"n": 0}
        out = {
            "n": int(a.size),
            "mean": float(a.mean()),
            "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)),
            "max": float(a.max()),
            "min": float(a.min()),
        }
        for p in extra_pct:
            out[f"p{p}"] = float(np.percentile(a, p))
        return out

    def within(self, limit: float, last: int | None = None) -> float:
        """|값| <= limit 인 비율 [%]. 지터 목표(±100us) 충족률에 쓴다."""
        a = self.values(last)
        if a.size == 0:
            return 0.0
        return float(np.mean(np.abs(a) <= limit) * 100.0)

    def histogram(self, bins: int = 40, last: int | None = None) -> tuple[list, list]:
        a = self.values(last)
        if a.size == 0:
            return [], []
        counts, edges = np.histogram(a, bins=bins)
        return counts.tolist(), [round(float(e), 3) for e in edges]
