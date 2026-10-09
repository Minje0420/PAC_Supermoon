#!/usr/bin/env bash
# 클라이언트 전체 테스트 (로봇·서버·카메라 없이). ROS 등 셸 PYTHONPATH 의 pytest 플러그인이 끼어들지 않게 비운다.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-.venv/bin/python}"
export PYTHONPATH=
echo "== ai_client" && "$PY" -m pytest tests -q
echo "== control (제어 계층)" && (cd control && "../$PY" -m pytest tests -q)
if [ -x hal/cpp/build.sh ]; then echo "== hal C++ (FK/IK/HAL 구동, 가짜 버스)" && (cd hal/cpp && ./build.sh >/tmp/pac_hal_build.log 2>&1 && tail -3 /tmp/pac_hal_build.log); fi
