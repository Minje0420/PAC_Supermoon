"""추론 지연 추정기 (다이어그램의 "지터 + noise 정보").

청크가 도착할 때마다 (t_recv - t_obs) 를 모아서
    - EMA 평균
    - 최근 창의 p95
    - 지터(표준편차)
를 추정한다.

용도
    1) 스냅샷에 실어 AI 계층으로 되돌린다 -> AI 의 "t + t_infer 예측"에 쓰인다.
    2) 약속 구간(commit horizon) 길이를 정한다: p95 + 여유.
       너무 짧으면 약속이 자주 깨지고, 너무 길면 오래된 계획에 오래 묶인다.
    3) 지터가 크면 블렌딩 tau 를 늘리고 필터 cutoff 를 낮춘다 (보수적으로).
"""

from __future__ import annotations

from collections import deque

import numpy as np

NS = 1e-9


class LatencyMonitor:
    def __init__(self, window: int = 50, alpha: float = 0.2, initial_ms: float = 100.0) -> None:
        self.window: deque[float] = deque(maxlen=window)
        self.alpha = alpha
        self.ema_ns = initial_ms * 1e6
        self.p95_ns = initial_ms * 1e6
        self.jitter_ns = 0.0
        self.n = 0

    def push(self, t_obs_ns: int, t_recv_ns: int) -> None:
        lat = float(max(0, t_recv_ns - t_obs_ns))
        self.n += 1
        self.window.append(lat)
        self.ema_ns = (1 - self.alpha) * self.ema_ns + self.alpha * lat
        arr = np.fromiter(self.window, dtype=float)
        self.p95_ns = float(np.percentile(arr, 95)) if arr.size >= 5 else max(self.ema_ns, lat)
        self.jitter_ns = float(arr.std()) if arr.size >= 2 else 0.0

    # ------------------------------------------------------------------
    def commit_horizon_ns(self, margin_ratio: float = 1.0, min_ms: float = 30.0, max_ms: float = 500.0) -> int:
        """약속 구간 길이 = p95 + margin_ratio * jitter, 상·하한 클램프."""
        h = self.p95_ns + margin_ratio * self.jitter_ns
        return int(np.clip(h, min_ms * 1e6, max_ms * 1e6))

    @property
    def ema_ms(self) -> float:
        return self.ema_ns * 1e-6

    @property
    def p95_ms(self) -> float:
        return self.p95_ns * 1e-6

    @property
    def jitter_ms(self) -> float:
        return self.jitter_ns * 1e-6
