"""재생 속도 스케일러 (버퍼가 마르면 시간축을 늘려 감속).

AI 가 늦어서 남은 청크가 곧 소진될 때, 끝까지 전속으로 재생하다가 딱 멈추면
속도가 불연속이 된다. 그래서 '남은 재생 시간'을 보고 미리 재생 속도를 줄인다.
동영상 스트리밍에서 버퍼가 마르면 재생을 늦추는 것과 같다.

    s = clip(remaining / t_low, 0, 1)        재생 배율 (0 = 정지, 1 = 정상 속도)
    play_t += s * dt                          궤적의 '시간축'만 늘린다

궤적의 모양(경로)은 그대로 두고 속도만 줄이기 때문에 경로 이탈이 없다.
주의: 도포 작업에서는 속도가 줄면 단위 길이당 토출량이 늘어난다.
      필요하면 공정 파라미터(펌프 duty)를 s 에 비례해 같이 줄여야 한다.
"""

from __future__ import annotations

import numpy as np


class RateScaler:
    def __init__(
        self,
        t_low_s: float = 0.15,
        ramp_up_s: float = 0.20,
        ramp_down_s: float = 0.10,
        t_exhausted_s: float = 0.005,
    ) -> None:
        self.t_low_s = float(t_low_s)
        self.ramp_up_s = float(ramp_up_s)
        self.ramp_down_s = float(ramp_down_s)
        # 재생이 느려지면 play_t 도 느려져서 remaining 이 0 에 점근만 하고 닿지 않는다.
        # 이 값보다 적게 남으면 소진된 것으로 보고 목표 배율을 0 으로 끊는다.
        self.t_exhausted_s = float(t_exhausted_s)
        self.rate = 0.0

    def reset(self, rate: float = 0.0) -> None:
        self.rate = float(rate)

    def update(self, remaining_s: float, dt_s: float, freeze: bool = False) -> float:
        """freeze=True 면 목표 배율을 0 으로 (HOLDING/FAULT)."""
        if freeze or remaining_s <= self.t_exhausted_s:
            target = 0.0
        else:
            target = float(np.clip(remaining_s / max(self.t_low_s, 1e-6), 0.0, 1.0))
        if target > self.rate:
            self.rate = min(target, self.rate + dt_s / max(self.ramp_up_s, 1e-6))
        else:
            self.rate = max(target, self.rate - dt_s / max(self.ramp_down_s, 1e-6))
        self.rate = float(np.clip(self.rate, 0.0, 1.0))
        return self.rate
