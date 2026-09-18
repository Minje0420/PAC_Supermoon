"""측정 결과를 사람이 읽는 표로.

제안서/보고서에 그대로 붙일 수 있는 형태를 목표로 한다.
숫자는 전부 실측값이고, 미션 목표(1 kHz, ±100 us)와 나란히 보여준다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def _row(label: str, s: dict, unit: str, width: int = 26) -> str:
    if not s or s.get("n", 0) == 0:
        return f"  {label:<{width}} (표본 없음)"
    return (f"  {label:<{width}} p50 {s['p50']:8.2f}   p95 {s['p95']:8.2f}   "
            f"p99 {s['p99']:8.2f}   max {s['max']:9.2f}  [{unit}]")


def format_summary(sm: dict, title: str = "제어 계층 성능 측정") -> str:
    out: List[str] = []
    out.append("=" * 78)
    out.append(f" {title}   ({sm['duration_s']:.1f} s, 목표 {sm['target_hz']:.0f} Hz)")
    out.append("=" * 78)

    out.append("① 제어주기와 지터")
    out.append(_row("주기 간격", sm["period_us"], "us"))
    out.append(_row("지터 |실제-목표|", sm["cycle_jitter_us"], "us"))
    ok = sm["cycle_in_target_pct"]
    mark = "달성" if ok >= 99.0 else ("주의" if ok >= 95.0 else "미달")
    out.append(f"  목표 ±{sm['jitter_target_us']:.0f} us 이내 비율: {ok:6.2f} %   [{mark}]")
    out.append(f"  주기 초과(overrun): {sm['overruns']} 회")
    out.append("")

    out.append("② 틱 연산시간 (주기 대비 여유)")
    out.append(_row("연산시간", sm["compute_us"], "us"))
    if sm["compute_us"].get("n"):
        budget = 1e6 / sm["target_hz"]
        use = sm["compute_us"]["p95"] / budget * 100
        out.append(f"  주기 예산 {budget:.0f} us 중 p95 사용률: {use:5.1f} %")
    out.append("")

    out.append("③ AI 추론")
    out.append(_row("추론시간 (t_obs→수신)", sm["infer_ms"], "ms"))
    out.append(_row("추론주기 (t_obs 간격)", sm["infer_period_ms"], "ms"))
    out.append("")

    out.append("④ 제어 반영 지연 / End-to-End")
    out.append(_row("반영 지연 (수신→전환)", sm["apply_ms"], "ms"))
    out.append(_row("End-to-End (t_obs→전환)", sm["e2e_ms"], "ms"))
    out.append("")

    out.append("⑤ 모드별 체류 시간")
    for k, v in sm["mode_pct"].items():
        bar = "█" * int(v / 2)
        out.append(f"  {k:<10} {v:6.2f} %  {bar}")
    if sm["events"]:
        out.append("")
        out.append("⑥ 예외 처리")
        for k, v in sorted(sm["events"].items(), key=lambda x: -x[1]):
            out.append(f"  {k:<28} {v}")
    out.append("=" * 78)
    return "\n".join(out)


def format_compare(rows: List[Dict], title: str = "조건·부하별 비교") -> str:
    """여러 실행 결과를 한 표로 (미션: AI 연산 부하 변화에 따른 성능 비교)."""
    out: List[str] = []
    out.append("=" * 104)
    out.append(f" {title}")
    out.append("=" * 104)
    out.append(f"{'조건':<12}{'AI 부하':<14}{'지터 p95':>10}{'지터 max':>10}{'±목표내':>9}"
               f"{'연산 p95':>10}{'추론 p50':>10}{'E2E p50':>9}{'E2E p95':>9}{'정상시간':>9}")
    out.append(f"{'':<12}{'':<14}{'[us]':>10}{'[us]':>10}{'[%]':>9}{'[us]':>10}{'[ms]':>10}"
               f"{'[ms]':>9}{'[ms]':>9}{'[%]':>9}")
    out.append("-" * 104)
    for r in rows:
        sm = r["summary"]
        j = sm["cycle_jitter_us"]
        jmax = max(abs(j.get("min", 0)), abs(j.get("max", 0))) if j.get("n") else 0
        tracking = sm["mode_pct"].get("TRACKING", 0.0) + sm["mode_pct"].get("DRAINING", 0.0)
        out.append(
            f"{r['condition']:<12}{r['load']:<14}"
            f"{j.get('p95', 0):>10.1f}{jmax:>10.1f}{sm['cycle_in_target_pct']:>9.1f}"
            f"{sm['compute_us'].get('p95', 0):>10.1f}{sm['infer_ms'].get('p50', 0):>10.1f}"
            f"{sm['e2e_ms'].get('p50', 0):>9.1f}{sm['e2e_ms'].get('p95', 0):>9.1f}{tracking:>9.1f}"
        )
    out.append("=" * 104)
    return "\n".join(out)


def save_json(path: str | Path, payload: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def save_csv(path: str | Path, rows: List[Dict]) -> Path:
    import csv

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = ["condition", "load", "duration_s", "jitter_p50_us", "jitter_p95_us", "jitter_max_us",
              "in_target_pct", "overruns", "compute_p95_us", "infer_p50_ms", "infer_p95_ms",
              "infer_period_p50_ms", "apply_p50_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_max_ms"]
    with p.open("w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            sm = r["summary"]
            j = sm["cycle_jitter_us"]
            wr.writerow({
                "condition": r["condition"], "load": r["load"], "duration_s": sm["duration_s"],
                "jitter_p50_us": round(j.get("p50", 0), 2), "jitter_p95_us": round(j.get("p95", 0), 2),
                "jitter_max_us": round(max(abs(j.get("min", 0)), abs(j.get("max", 0))), 2),
                "in_target_pct": sm["cycle_in_target_pct"], "overruns": sm["overruns"],
                "compute_p95_us": round(sm["compute_us"].get("p95", 0), 2),
                "infer_p50_ms": round(sm["infer_ms"].get("p50", 0), 2),
                "infer_p95_ms": round(sm["infer_ms"].get("p95", 0), 2),
                "infer_period_p50_ms": round(sm["infer_period_ms"].get("p50", 0), 2),
                "apply_p50_ms": round(sm["apply_ms"].get("p50", 0), 2),
                "e2e_p50_ms": round(sm["e2e_ms"].get("p50", 0), 2),
                "e2e_p95_ms": round(sm["e2e_ms"].get("p95", 0), 2),
                "e2e_max_ms": round(sm["e2e_ms"].get("max", 0), 2),
            })
    return p
