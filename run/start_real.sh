#!/usr/bin/env bash
# 실물 배포 (Piper, CAN): 제어 계층 + C++ PiperHal + AI 노드(원격 추론, RealSense 2대).
#   SERVER=tcp://100.x.y.z:5560 ./run/start_real.sh [초]
# 처음에는 반드시: (1) hal/cpp/build/piper_can_probe 로 각도·부호 확인  (2) run_robot.py --hal piper-fake 로 연결 점검
# 펜 토출은 기본 off 다 (EEF_MODE=gripper_threshold 로 켠다).
set -euo pipefail
cd "$(dirname "$0")/.."
SERVER="${SERVER:?SERVER=tcp://<정책 서버>:5560 를 지정하세요}"
DURATION="${1:-0}"
EEF_MODE="${EEF_MODE:-off}"
WRIST_SERIAL="${WRIST_SERIAL:-352122271129}"
OVERVIEW_SERIAL="${OVERVIEW_SERIAL:-233622076974}"
export PYTHONPATH=
.venv/bin/python run/run_robot.py --hal piper-can --duration "$DURATION" &
ROBOT=$!
trap 'kill $ROBOT 2>/dev/null || true; wait $ROBOT 2>/dev/null || true' EXIT INT TERM
sleep 3
echo "[start_real] 준비 자세 이동이 끝나면 AI 노드를 시작합니다 (Enter)"; read -r _
.venv/bin/python -m ai_client.ai_node --policy-server "$SERVER" \
    --camera realsense --wrist-serial "$WRIST_SERIAL" --overview-camera realsense --overview-serial "$OVERVIEW_SERIAL" \
    --eef-mode "$EEF_MODE" &
NODE=$!
wait $ROBOT; kill $NODE 2>/dev/null || true
