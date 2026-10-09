#!/usr/bin/env bash
# 제어 계층 테스트 실행.
#
# PYTHONPATH= : 이 PC 의 ROS 2(jazzy) 가 PYTHONPATH 에 들어와 있어서, pytest 가
#               ROS 의 launch_testing 플러그인을 자동으로 불러오다가 yaml 이 없어 죽는다.
#               이 명령에서만 그 경로를 안 보이게 한다 (ROS 를 끄는 게 아니다).
# PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 : pytest 의 플러그인 자동 로드를 끈다. 같은 문제 방지.
#
# 사용:  ./run_tests.sh            전체
#        ./run_tests.sh -k switch  이름에 switch 가 들어간 것만
#        ./run_tests.sh -v         자세히
set -euo pipefail
cd "$(dirname "$0")"
# 인자 없이 부르면 조용히(-q). 인자를 주면 그대로 넘긴다.
# (-q 를 항상 붙이면 -v 와 상쇄되어 -v 가 먹지 않는다)
if [ $# -eq 0 ]; then set -- -q; fi
PYTHONPATH= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ./.venv/bin/python -m pytest tests/ "$@"
