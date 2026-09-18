"""성능 측정 모듈 테스트 (미션 요구사항 ⑤).

측정값이 '정의대로' 계산되는지 본다. 실제 지터 수치는 tools/bench.py 로 잰다.
"""

import numpy as np

from control_layer.metrics.collector import MetricsCollector, MetricsConfig
from control_layer.metrics.report import format_compare, format_summary
from control_layer.metrics.samples import Samples
from control_layer.protocol.messages import ControlMode

MS = 1_000_000


def test_samples_percentiles_and_wrap():
    s = Samples("t", "us", capacity=100)
    for v in range(150):  # 용량을 넘겨 감기게 한다
        s.add(float(v))
    assert len(s) == 100
    a = s.values()
    assert a[0] == 50.0 and a[-1] == 149.0  # 최근 100 개만 남는다
    sm = s.summary()
    assert sm["min"] == 50.0 and sm["max"] == 149.0
    assert abs(sm["p50"] - 99.5) < 1.0


def test_within_target_ratio():
    s = Samples("jitter", "us", 1000)
    for v in [10, -20, 50, -90, 150, -300]:
        s.add(float(v))
    assert abs(s.within(100.0) - 4 / 6 * 100) < 1e-6  # |값| <= 100 인 것 4개


def test_cycle_jitter_measured_against_target_period():
    c = MetricsCollector(MetricsConfig(period_ns=1_000_000))
    t = 0
    # 깨어난 간격 [ns]: 목표 1 ms 대비 +50us, -100us, +2500us
    for d in [1_000_000, 1_050_000, 900_000, 3_500_000]:
        t += d
        c.note_cycle(t)
    j = c.cycle_us.values()
    assert len(j) == 3
    assert np.allclose(j, [50.0, -100.0, 2500.0], atol=1e-3)
    assert abs(c.cycle_us.within(100.0) - 2 / 3 * 100) < 1e-6


def test_overrun_counts_only_big_misses():
    c = MetricsCollector(MetricsConfig(period_ns=1_000_000))
    t = 0
    for d in [1_000_000, 1_500_000, 3_000_000]:  # 1.5배는 overrun 아님, 3배는 overrun
        t += d
        c.note_cycle(t)
    assert c.overruns == 1


def test_e2e_is_split_into_inference_and_apply():
    """End-to-End = 추론시간 + 반영 지연. 반영은 '도착'이 아니라 '전환' 시점."""
    c = MetricsCollector()
    t_obs, t_recv, t_apply = 0, 120 * MS, 155 * MS
    c.note_chunk_arrival(t_obs, t_recv)
    c.note_apply(t_obs, t_recv, t_apply)
    assert abs(c.infer_ms.values()[0] - 120.0) < 1e-3
    assert abs(c.apply_ms.values()[0] - 35.0) < 1e-3
    assert abs(c.e2e_ms.values()[0] - 155.0) < 1e-3


def test_inference_period_from_consecutive_observations():
    c = MetricsCollector()
    for k in range(4):
        c.note_chunk_arrival(k * 100 * MS, k * 100 * MS + 90 * MS)
    assert np.allclose(c.infer_period_ms.values(), [100.0, 100.0, 100.0], atol=1e-3)


def test_mode_time_and_summary_shape():
    c = MetricsCollector(MetricsConfig(period_ns=1_000_000))
    for i in range(1000):
        c.note_cycle((i + 1) * 1_000_000)
        c.note_compute(150_000)
        c.note_mode(int(ControlMode.TRACKING) if i < 800 else int(ControlMode.HOLDING), 0.001)
    c.note_chunk_arrival(0, 100 * MS)
    c.note_apply(0, 100 * MS, 130 * MS)
    c.note_event("track_reject:too_old")

    sm = c.summary()
    assert abs(sm["mode_pct"]["TRACKING"] - 80.0) < 0.5
    assert abs(sm["mode_pct"]["HOLDING"] - 20.0) < 0.5
    assert sm["cycle_in_target_pct"] == 100.0
    assert abs(sm["compute_us"]["p50"] - 150.0) < 1e-3
    assert sm["events"]["track_reject:too_old"] == 1
    # 리포트가 예외 없이 만들어지고 핵심 숫자가 들어간다
    txt = format_summary(sm)
    assert "제어주기와 지터" in txt and "End-to-End" in txt
    assert "조건·부하별" in format_compare([{"condition": "normal", "load": "none", "summary": sm}])


def test_live_summary_is_cheap_and_bounded():
    c = MetricsCollector(MetricsConfig(period_ns=1_000_000, live_window=100))
    for i in range(5000):
        c.note_cycle((i + 1) * 1_000_000 + (0 if i < 4900 else 500_000))
        c.note_compute(100_000)
    live = c.live()
    # 최근 100 개만 보므로 최근에 생긴 큰 지터가 반영된다
    assert live["cycle_max_us"] > 100
    assert set(live) >= {"cycle_p95_us", "cycle_in_target_pct", "compute_p95_us", "e2e_p50_ms", "overruns"}
