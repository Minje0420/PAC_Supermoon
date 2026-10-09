# pac2026-client — 로봇 쪽 (Jetson Thor)

학습된 정책을 **정책 서버(pac2026-server)에서 받아** 제어 계층과 HAL을 거쳐 **시뮬레이션 또는 실물 로봇**에 배포한다.
추론(GPU)은 서버가 하고, 이 저장소는 torch/lerobot 없이 돈다.

```
                         [GPU PC: pac2026-server]
                         policy_server.py (ACT, seam 특징 계산)
                                   ▲ tcp REQ/REP (이미지 + state  ->  32x7 청크), Tailscale
[로봇 PC: pac2026-client]          │
  ai_client/ai_node.py  ───────────┘  카메라(RealSense 2대 / 시뮬 스트림) + 좌표 변환(frame_adapter)
        ▲ StateSnapshot                │ ActionChunk
        │ ipc:///tmp/pac_snapshot      ▼ ipc:///tmp/pac_action
  run/run_robot.py   = control/control_layer (청크 검증·궤적·블렌딩·리미터, Python 기준 구현 500 Hz)
        │ send_target / read_state (HalClient)
        ├── sim/piper_sim_hal.py   MuJoCo Piper 부스 (카메라 렌더 -> ai_node, 채점)
        ├── hal (C++) PiperHal     + 가짜 버스 | 실제 CAN(can0)   ← hal/bindings/pac_hal_native
        └── control SimHal         점 하나짜리 가짜 로봇 (배관 점검)
```

출처: `control/`, `hal/` 은 PAC_hal(제어 계층·HAL) 그대로, `ai_client/` 는 pac2026_dataset의 AI 노드를 원격 추론용으로
정리한 것이다. 새로 만든 것은 `hal/bindings/`(C++ HAL → Python), `sim/`(MuJoCo Piper 부스 HAL), `run/`(실행기),
`ai_client/frame_adapter.py`(좌표 변환), `tests/`.

## 폴더

| 폴더 | 내용 |
|---|---|
| `ai_client/` | AI 노드: 스냅샷 수신 → 카메라 → 정책 서버 원격 추론 → 청크 송신. `frame_adapter.py` 좌표 변환, `protocol.py` 는 제어 계층 규약을 그대로 재사용, `bench_inference.py` 추론 지연 벤치마크 |
| `control/` | 제어 계층 (PAC_hal `control/`, 자체 README·docs·tests·C++ 빠른 경로) |
| `hal/` | HAL (PAC_hal `hal/`): Piper·SO-arm C++ HAL, URDF, 설정 `hal/config/*.json`, `bindings/` |
| `sim/` | Piper 부스 MuJoCo 모델(HAL URDF 기구학) + 시뮬 HAL + 선 텍스처 |
| `run/` | `run_robot.py`(제어 루프 + HAL), `start_sim.sh`, `start_real.sh` |
| `tests/` | ai_client 테스트, `test_protocol_compat.py`(청크 조립·클립·validator 통과 + 서버 규약 복사본과 바이트 일치). `./run_tests.sh` 가 control·HAL C++ 테스트까지 돌린다 |

## 설치

```bash
./setup.sh      # .venv + requirements.txt + C++ HAL 파이썬 모듈 빌드 + 전체 테스트
```

Python 3.10+, g++(C++17). RealSense는 `pip install pyrealsense2`(Jetson은 librealsense 소스 빌드).
ROS 가 셸에 잡혀 있으면 그 pytest 플러그인이 끼어드므로 명령 앞에 `PYTHONPATH=` 를 둔다(스크립트들은 이미 그렇게 한다).

## 실행

정책 서버(GPU PC)를 먼저 띄운다: `pac2026-server` 에서
`PYTHONPATH=. uv run python ai_layer/control_bridge/policy_server.py --checkpoint outputs/<모델>/last` (tcp 5560).

```bash
# 0) 서버 연결·지연만 확인 (로봇·카메라 없이)
PYTHONPATH= .venv/bin/python -m ai_client.ai_node --policy-server tcp://<서버>:5560 --fake-snapshot --dry-run --iterations 30
#    단계별 지연(p50/p95/max: 서버 추론 / 네트워크 / 좌표 변환 / 끝-끝, max_age 300ms 대비 여유)
PYTHONPATH= .venv/bin/python -m ai_client.bench_inference --policy-server tcp://<서버>:5560

# 1) 시뮬 배포 — 제어 계층 + MuJoCo Piper 부스 + AI 노드. 끝나면 채점 결과(progress, cov5, 선까지 거리)
SERVER=tcp://<서버>:5560 ./run/start_sim.sh curve 1 90

# 2) 실물 전 점검 — 실제와 같은 C++ HAL 코드, 모터 없음
PYTHONPATH= .venv/bin/python run/run_robot.py --hal piper-fake --duration 30

# 3) 실물 — 처음이면 hal/cpp/build/piper_can_probe 로 각도·부호부터 확인 (읽기만 함)
SERVER=tcp://<서버>:5560 ./run/start_real.sh            # 펜 토출은 기본 off (EEF_MODE=gripper_threshold)
```

시작하면 로봇이 **home 자세**로 천천히 이동한 뒤 제어 루프·AI 노드가 시작한다. home 은 기본으로 학습 데이터 시연의
시작 위치(`hal/config/*.json` 의 `home_flange`, 플랜지 (0.212, 0.003, 0.293) → 그리기 자세 펜촉 TCP 약 (0.312, 0.003, 0.055))이고,
`run_robot.py --home ready` / `HOME_POSE=ready ./run/start_real.sh` 면 예전 `ready_point` 다. `start_real.sh` 는 'yes' 확인 한 번
뒤 home 도착(스냅샷 소켓 생성)을 기다렸다가 AI 노드를 자동으로 띄운다.

따로 띄울 때: `run/run_robot.py --hal {sim,piper-sim,piper-fake,piper-can,so-arm-fake}` 와
`python -m ai_client.ai_node --policy-server ... --camera {realsense,zmq,blank} --overview-camera {realsense,zmq,none}`.
EE 모니터: `PYTHONPATH= .venv/bin/python control/tools/ee_monitor.py`.

## 좌표 규약 (중요)

- 모델(Piper)은 **Piper SDK 플랜지 pose**(베이스 좌표, rot6d)를 state로, **플랜지 증분**을 action으로 학습했다.
- 제어 계층·HAL은 **펜촉 TCP** pose, "그리기 자세 = 단위 쿼터니언", `yaw_only` 로 주고받는다.
- `ai_client/frame_adapter.py`(`--state-frame piper_hal_tcp`, 기본)가 둘을 바꾼다. 근거:
  HAL URDF(`hal/piper/piper_kinematic.urdf`)의 link6 는 실물 데이터셋의 SDK 플랜지와 평균 0.09mm 이내로 같고,
  TCP 는 그 URDF 의 `gripper_base_to_tcp`. **PAC_hal 에서 펜 장착(`hal/tools/piper_pen_tcp.py`)을 바꾸면
  `frame_adapter.py` 의 `PIPER_HAL_TCP_XYZ/RPY` 도 같은 값으로 바꿀 것.**

## 알려진 문제 / 결정이 필요한 것

1. **그리기 자세가 학습 데이터와 15.5° 다르다.** HAL 은 `grip_pitch_deg 60`(플랜지가 수직에서 30°)으로 고정하고,
   실물 시연은 14.5° 였다. 시뮬에서 비교(같은 모델 `bc_piper_psim_all130`, curve:1):
   - HAL 그대로: 선으로 내려가지 않고 +y 로 계속 가다 작업공간을 벗어나 FAULT (progress 0%)
   - 데이터 자세(TCP rpy `π,-14.5°,π`, `PAC_TCP_RPY="3.14159265359,-0.253073,3.14159265359"` 로 시험 가능):
     종이 1cm 위로 내려와 좌→우로 그리고 들어 올리는 동작을 함. 다만 선 추종은 아직 부정확(선까지 평균 32mm)하고
     일부 자세에서 `ik_unreachable` → FAULT.
   - 결론: 실물 전에 `piper_pen_tcp.py --grip-pitch-deg ≈75.5`(+ 실측 펜 기울기)로 HAL TCP 를 다시 만들고
     `frame_adapter.py` 값을 맞추거나, HAL 자세로 시연을 다시 모아 학습해야 한다.
2. **작업공간 높이.** `hal/config/piper.json` 은 펜촉 z ≤ 0.07(home 에서 출발하려고 0.03 에서 올림, 2026-10-09). 이 범위를
   넘으면 청크가 거부되고 2초 뒤 FAULT. 시뮬은 `piper_sim.json`(z ≤ 0.08)을 쓴다. 실물 값은 측정 후 정할 것.
3. **제어 루프는 Python 기준 구현(500 Hz)이다.** PAC_hal 의 목표는 C++ 빠른 경로(1 kHz)지만 그 실행기는 아직 없다.
   HAL 자체는 C++ 원본(I/O 스레드, IK, 준비 자세, 관절 스텝 제한)을 그대로 쓴다.
4. **SO-101 실물 버스(Feetech)는 HAL 에 아직 없다** — `so-arm-fake` 만 된다.
5. 실물 CAN 경로(`piper-can`)는 **실기 미검증**이다 (가짜 버스와 PAC_hal C++ 테스트로만 확인).
