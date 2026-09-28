#!/usr/bin/env bash
# SO-arm HAL (C++) 빌드 + 실행
#
#   ./build.sh                     # 기본 경로에서 제어 계층 헤더를 찾는다
#   CONTROL_CPP=/경로/control/cpp ./build.sh
set -euo pipefail
cd "$(dirname "$0")"

CONTROL_CPP="${CONTROL_CPP:-../../PAC_Supermoon/control/cpp}"
if [ ! -f "$CONTROL_CPP/include/ctl/hal/threaded_hal.hpp" ]; then
  echo "제어 계층 헤더를 찾을 수 없습니다: $CONTROL_CPP/include"
  echo "CONTROL_CPP=/경로/PAC_Supermoon/control/cpp ./build.sh 처럼 지정하세요."
  exit 1
fi

mkdir -p build
g++ -std=c++17 -O2 -Wall -Wextra -pthread \
    -I. -I"$CONTROL_CPP/include" \
    test_so_arm_hal.cpp -o build/test_so_arm_hal
echo "빌드 완료: build/test_so_arm_hal"
./build/test_so_arm_hal golden_fk.txt
