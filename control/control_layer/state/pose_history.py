"""측정 pose 이력 링버퍼.

AI 계층이 t_obs 시점에 어떤 pose 를 봤는지 제어 계층이 직접 조회하기 위한 것.
이렇게 하면 기준 pose 의 출처가 하나(제어 계층의 측정값)로 정리되고,
    - 모델이 pose 를 입력으로 받든(ACT/pi0/SmolVLA)
    - 이미지에서 스스로 추정하든(OpenVLA 계열)
AI 계층은 t_obs 만 보내면 된다. 모델을 고칠 필요가 없다.

주의: 명령값(commanded)이 아니라 **측정값**을 넣어야 한다.
카메라 촬영 시각과 pose 측정 시각의 오프셋은 한 번 캘리브레이션해서 t_obs 에 반영한다.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..geometry.se3 import Pose, pose_interp


class PoseHistory:
    def __init__(self, capacity: int = 2000) -> None:  # 1kHz * 2 s
        self.capacity = capacity
        self._t = np.zeros(capacity, dtype=np.int64)
        self._pose = np.zeros((capacity, 7))
        self._n = 0
        self._head = 0  # 다음에 쓸 위치

    def __len__(self) -> int:
        return self._n

    def push(self, t_ns: int, pose: Pose) -> None:
        self._t[self._head] = t_ns
        self._pose[self._head] = pose.as_array()
        self._head = (self._head + 1) % self.capacity
        self._n = min(self._n + 1, self.capacity)

    # ------------------------------------------------------------------
    def _ordered_index(self, i: int) -> int:
        """0 = 가장 오래된 것."""
        start = (self._head - self._n) % self.capacity
        return (start + i) % self.capacity

    def time_range(self) -> tuple[int, int]:
        if self._n == 0:
            return (0, 0)
        return (int(self._t[self._ordered_index(0)]), int(self._t[self._ordered_index(self._n - 1)]))

    def latest(self) -> Optional[tuple[int, Pose]]:
        if self._n == 0:
            return None
        i = self._ordered_index(self._n - 1)
        return int(self._t[i]), Pose.from_array(self._pose[i])

    def sample(self, t_ns: int) -> Optional[Pose]:
        """t_ns 시점의 pose (선형 + slerp 보간). 이력 범위를 벗어나면 None."""
        if self._n == 0:
            return None
        t0, t1 = self.time_range()
        if t_ns < t0 or t_ns > t1:
            return None
        # 이진 탐색 (시각은 단조 증가)
        lo, hi = 0, self._n - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if int(self._t[self._ordered_index(mid)]) <= t_ns:
                lo = mid
            else:
                hi = mid
        i0, i1 = self._ordered_index(lo), self._ordered_index(hi)
        ta, tb = int(self._t[i0]), int(self._t[i1])
        pa, pb = Pose.from_array(self._pose[i0]), Pose.from_array(self._pose[i1])
        if tb <= ta:
            return pa
        f = (t_ns - ta) / (tb - ta)
        return pose_interp(pa, pb, float(np.clip(f, 0.0, 1.0)))
