#!/usr/bin/env bash
# C++ HAL(hal/cpp) -> Python 모듈 pac_hal_native 빌드.
#   PYTHON=../../.venv/bin/python ./build.sh     (기본: 저장소 루트 .venv 의 python)
# 결과: hal/bindings/pac_hal_native.<abi>.so  (run/run_robot.py 가 이 폴더를 sys.path 에 넣는다)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
CONTROL_CPP="$ROOT/control/cpp/include"
EXT="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PYINC="$("$PYTHON" -m pybind11 --includes)"
# shellcheck disable=SC2086
g++ -std=c++17 -O2 -Wall -Wextra -shared -fPIC -pthread $PYINC -I../cpp -I"$CONTROL_CPP" \
    pac_hal_native.cpp -o "pac_hal_native$EXT"
echo "빌드 완료: hal/bindings/pac_hal_native$EXT"
