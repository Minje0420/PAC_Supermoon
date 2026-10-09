#!/usr/bin/env bash
# 실물 배포 (Piper, CAN): 제어 계층 + C++ PiperHal + AI 노드(원격 추론, RealSense 2대).
#   SERVER=tcp://100.x.y.z:5560 ./run/start_real.sh [초]
# 처음에는 반드시: (1) hal/cpp/build/piper_can_probe 로 각도·부호 확인  (2) run_robot.py --hal piper-fake 로 연결 점검
# 펜 토출은 기본 off 다 (EEF_MODE=gripper_threshold 로 켠다).
# 시작하면 home(학습 데이터 시작 자세, HOME_POSE=ready 면 json ready_point)으로 천천히 이동하고, 도착하면 AI 노드가 자동으로 시작한다.
set -euo pipefail
cd "$(dirname "$0")/.."
SERVER="${SERVER:?SERVER=tcp://<정책 서버>:5560 를 지정하세요}"
DURATION="${1:-0}"
EEF_MODE="${EEF_MODE:-off}"
WRIST_SERIAL="${WRIST_SERIAL:-352122271129}"
OVERVIEW_SERIAL="${OVERVIEW_SERIAL:-233622076974}"
HOME_POSE="${HOME_POSE:-data}"  # data | ready
SNAP=/tmp/pac_snapshot
export PYTHONPATH=
echo "[start_real] *** 실물 Piper 가 움직입니다 *** 작업공간을 비우고 비상정지를 준비하세요."
echo "  시작하면 home($HOME_POSE) 자세로 천천히 이동하고, 도착하면 AI 노드가 자동으로 시작합니다."
read -r -p "  계속하려면 'yes' 입력: " ans
[ "${ans,,}" = "yes" ] || { echo "취소"; exit 1; }
rm -f "$SNAP"  # 이전 실행의 소켓 파일 (run_robot 이 home 도착 뒤 다시 bind 한다)
.venv/bin/python run/run_robot.py --hal piper-can --duration "$DURATION" --home "$HOME_POSE" --yes &
ROBOT=$!
trap 'kill $ROBOT 2>/dev/null || true; wait $ROBOT 2>/dev/null || true' EXIT INT TERM
# home 이동이 끝나야 run_robot 이 스냅샷 소켓을 bind 한다 -> 그때 AI 노드 시작
until [ -S "$SNAP" ]; do
    kill -0 $ROBOT 2>/dev/null || { echo "[start_real] run_robot 이 종료됨 (home 이동 실패?)"; exit 1; }
    sleep 0.2
done
echo "[start_real] home 도착 -> AI 노드 시작"
.venv/bin/python -m ai_client.ai_node --policy-server "$SERVER" \
    --camera realsense --wrist-serial "$WRIST_SERIAL" --overview-camera realsense --overview-serial "$OVERVIEW_SERIAL" \
    --eef-mode "$EEF_MODE" &
NODE=$!
wait $ROBOT; kill $NODE 2>/dev/null || true
