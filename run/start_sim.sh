#!/usr/bin/env bash
# 시뮬 배포: 제어 계층 + MuJoCo Piper 부스(HAL) + AI 노드(원격 추론). Ctrl-C 로 둘 다 끈다.
#   SERVER=tcp://100.x.y.z:5560 ./run/start_sim.sh [scene] [variant] [초]
# 종료하면 run_robot.py 가 선 따라 그리기 채점 결과를 찍는다.
set -euo pipefail
cd "$(dirname "$0")/.."
SERVER="${SERVER:?SERVER=tcp://<정책 서버>:5560 를 지정하세요}"
SCENE="${1:-curve}"; VARIANT="${2:-0}"; DURATION="${3:-90}"
export PYTHONPATH= MUJOCO_GL="${MUJOCO_GL:-egl}"
.venv/bin/python run/run_robot.py --hal piper-sim --scene "$SCENE" --variant "$VARIANT" --duration "$DURATION" &
ROBOT=$!
trap 'kill $ROBOT 2>/dev/null || true; wait $ROBOT 2>/dev/null || true' EXIT INT TERM
sleep 6
.venv/bin/python -m ai_client.ai_node --policy-server "$SERVER" --camera zmq --overview-camera zmq \
    --eef-mode gripper_threshold --quiet &
NODE=$!
wait $ROBOT; kill $NODE 2>/dev/null || true
