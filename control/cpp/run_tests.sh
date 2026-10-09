#!/usr/bin/env bash
# C++ 빠른 경로 빌드 + 테스트.
#   1) Python 기준 구현으로 골든 데이터 생성 (tools/export_golden.py)
#   2) 빌드 (cmake + ninja)
#   3) 단위/골든 테스트 + 무할당 테스트
#
# 사용
#   ./cpp/run_tests.sh              # 전부
#   ./cpp/run_tests.sh --no-export  # 골든을 다시 뽑지 않는다 (Python 을 안 바꿨을 때)
#
# 필요: cmake, ninja(없으면 make), g++, libgtest-dev, nlohmann-json3-dev, ../.venv (setup_venv.sh)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"

if [[ "${1:-}" != "--no-export" ]]; then
  echo "== 골든 데이터 생성 (Python 기준 구현)"
  PYTHONPATH= "$ROOT/.venv/bin/python" "$ROOT/tools/export_golden.py" | sed "s|$ROOT/||"
fi

echo "== 빌드"
GEN=()
command -v ninja >/dev/null && GEN=(-G Ninja)
[[ -f "$HERE/build/CMakeCache.txt" ]] || cmake -S "$HERE" -B "$HERE/build" "${GEN[@]}" >/dev/null
cmake --build "$HERE/build"

echo "== 테스트"
"$HERE/build/ctl_tests" --gtest_brief=1
"$HERE/build/ctl_test_no_alloc"
