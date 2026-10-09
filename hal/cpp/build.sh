#!/usr/bin/env bash
# HAL (C++) 빌드 + 실행 — SO-arm, Piper
#
#   ./build.sh                     # 같은 저장소의 control/cpp 를 쓴다
#   CONTROL_CPP=/경로/control/cpp ./build.sh
#
# 테스트는 제어 계층 FastLoop 을 실제로 붙이므로 control/cpp/src 도 함께 빌드한다.
# build/piper_can_probe 는 실기 첫 점검용 (읽기만 한다). 테스트에서는 실행하지 않는다.
set -euo pipefail
cd "$(dirname "$0")"

CONTROL_CPP="${CONTROL_CPP:-../../control/cpp}"
if [ ! -f "$CONTROL_CPP/include/ctl/hal/threaded_hal.hpp" ]; then
  echo "제어 계층 헤더를 찾을 수 없습니다: $CONTROL_CPP/include"
  echo "CONTROL_CPP=/경로/control/cpp ./build.sh 처럼 지정하세요."
  exit 1
fi

CXX=(g++ -std=c++17 -O2 -Wall -Wextra -pthread -I. -I"$CONTROL_CPP/include")
CTL_SRC=("$CONTROL_CPP"/src/loop/fast_loop.cpp "$CONTROL_CPP"/src/trajectory/*.cpp)

mkdir -p build
"${CXX[@]}" test_so_arm_hal.cpp "${CTL_SRC[@]}" -o build/test_so_arm_hal
"${CXX[@]}" test_piper_hal.cpp "${CTL_SRC[@]}" -o build/test_piper_hal
"${CXX[@]}" piper_can_probe.cpp -o build/piper_can_probe
echo "빌드 완료: build/test_so_arm_hal, build/test_piper_hal, build/piper_can_probe"

status=0
./build/test_so_arm_hal golden_fk.txt || status=1
./build/test_piper_hal golden_fk_piper.txt || status=1
exit $status
