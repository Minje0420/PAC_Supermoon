#!/usr/bin/env bash
# 클라이언트 설치: 가상환경 + 패키지 + C++ HAL 파이썬 모듈 빌드 + 테스트.
#   ./setup.sh            (uv 가 있으면 uv, 없으면 python3 -m venv)
# 시스템 파이썬 3.10 이상, g++(C++17) 필요. RealSense 는 requirements.txt 주석 참고.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ ! -d .venv ]; then
  if command -v uv >/dev/null 2>&1; then uv venv --python "$(command -v "$PYTHON_BIN")" --prompt client-venv .venv
  else "$PYTHON_BIN" -m venv --prompt client-venv .venv; fi
fi
if command -v uv >/dev/null 2>&1; then uv pip install --python .venv/bin/python -r requirements.txt
else .venv/bin/python -m pip install -r requirements.txt; fi
./hal/bindings/build.sh
./run_tests.sh
echo "설치 완료. README.md 의 '실행' 참고."
