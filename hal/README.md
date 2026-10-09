# HAL (SO-arm + GoPro, AgileX Piper)

두 로봇이 같은 HAL 본체(`cpp/arm_hal.hpp`)와 같은 자세 규약을 쓴다. 제어 계층은 로봇 이름을 모르고
월드 EEF pose + eef(3D 펜) 만 보낸다. 같은 명령으로 두 로봇을 움직이는 것은 `cpp/test_piper_hal.cpp` [5] 에서 확인한다.

## 폴더 — 공통
- `cpp/kin_math.hpp` : 행렬·쿼터니언, URDF 사슬 FK, DLS 위치+자세 IK (관절 수는 템플릿, 외부 라이브러리 없음)
- `cpp/arm_hal.hpp` : `ctl::ThreadedHal` 상속 HAL 본체 (준비 자세 이동, IK, 관절 스텝 제한, 펜 신호) + `JointBus` 인터페이스 + 가짜 버스
- `tools/gen_cpp_model.py` : URDF -> 기구 사슬·관절 한계 C++ 헤더 생성기 (`--namespace`, `--joints`, `--tcp`)
- `tools/make_kinematic_urdf.py` : 3D 모양 파일을 뺀 계산 전용 URDF 생성 (`--tcp-parent` 로 TCP 링크도 붙인다)
- `cpp/build.sh` : C++ 빌드 + 두 로봇 테스트 실행

## 폴더 — SO-arm
- `so_arm/yaw_only_ik.py` : **툴 수직 아래 + yaw 추종 IK** (제어 계층의 `orientation="yaw_only"` 규약을 지킨다)
- `so_arm/ik_solver_v7.py` : 민제님 원본 IK (yaw 자유). 비교용으로 남겨둠. import 한 줄만 `placo_fk` 로 바꿈
- `so_arm/placo_fk.py` : LeRobot FK 부분만 떼어낸 것 (lerobot 전체 설치 불필요)
- `so_arm/so_arm_kinematic.urdf` : 3D 모양 파일을 뺀 계산 전용 URDF (FK 결과 동일)
- `config/so_arm.json` : RobotCapabilities 초안
- `tests/ik_roundtrip.py` : 민제님 원본 IK 왕복 테스트
- `tests/test_yaw_only_ik.py` : yaw_only IK 검증 (작업공간 / yaw 범위 / 용접선 / 시간)

- `cpp/so_arm_kinematics.hpp` : C++ FK + yaw_only IK
- `cpp/so_arm_hal.hpp` : SO-arm 특성 + 기본값 (`SoArmHal`, `SimJointBus`, `SoArmHalParams`)
- `cpp/so_arm_model.hpp` : URDF 에서 뽑은 기구 사슬 상수 (자동 생성)
- `cpp/test_so_arm_hal.cpp` : C++ 검증
- `tests/gen_golden_fk.py` : C++ FK 대조용 기준값 생성

## 폴더 — Piper
- `piper/piper.urdf`, `piper/meshes/`, `piper/LICENSE` : `/SHARED/robots/piper/urdf` 복사본 (출처는 `piper/README.md`)
- `piper/piper_kinematic.urdf` : 위 URDF 에서 모양을 빼고 펜촉 `tcp_link` 를 붙인 것
- `tools/piper_pen_tcp.py` : 펜 장착 값으로 펜촉 TCP 를 계산해 위 URDF 와 `cpp/piper_model.hpp` 를 다시 만든다
- `cpp/piper_model.hpp` : 기구 사슬·관절 한계 (자동 생성)
- `cpp/piper_kinematics.hpp` : C++ FK + 6D IK
- `cpp/piper_hal.hpp` : Piper 특성 + 기본값 (`PiperHal`, `SimJointBus`, `PiperHalParams`)
- `cpp/piper_can_bus.hpp` : 실제 Piper CAN 버스 (SocketCAN) — `PiperCanBus`, `SocketCanPort`
- `cpp/piper_can_probe.cpp` : 실기 첫 점검 도구 (**읽기만 한다**)
- `cpp/test_piper_hal.cpp` : C++ 검증 (가짜 버스 + 가짜 Piper CAN)
- `tests/gen_golden_fk_piper.py` : C++ FK 대조용 기준값 생성 (placo)
- `config/piper.json` : RobotCapabilities 초안

## 실행
```bash
cd hal
uv venv --python "$(command -v python3)" --prompt hal-venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
PYTHONPATH= .venv/bin/python tests/test_yaw_only_ik.py
PYTHONPATH= .venv/bin/python tests/ik_roundtrip.py
```
`requirements.txt` 에서 `cmeel-boost~=1.87.0` 을 빼면 placo 가 import 되지 않는다 (placo 휠이 boost 1.87 로 빌드됨).

## 자세 규약 (제어 계층과 공유)
- 툴이 수직 아래를 향하는 자세 = 쿼터니언 **(0,0,0,1)**. 거기에 월드 z 회전(yaw)만 얹는다.
- HAL 은 목표 쿼터니언에서 yaw 만 뽑아 쓰고 기울기는 버린다.
- yaw 를 못 만들면(wrist_roll 한계) `ok=False`, `note="yaw_out_of_range"`.

## EEF = 3D 펜
- `eef=1` → 그리퍼를 쥔다(`gripper` 5.236 rad) → 3D 펜 토출. `eef=0` → 편다(0 rad).
- IK 실패·관절 스텝 제한에 걸린 사이클에는 HAL 이 스스로 펜을 멈춘다. 제어 계층도 FAULT 면 `eef=0` 을 보낸다.
- 실기에서는 펜 버튼이 눌리는 각도로 `SoArmHalParams::gripper_closed` 를 맞춘다.

## 측정값 (2026-10-08, 파이썬 기준)
| 항목 | 값 |
|---|---|
| 용접선 추종 위치 오차 | 중간 0.007 mm / 최대 0.010 mm |
| 자세 오차 | 최대 0.001 도 |
| IK 한 번 | 중간 0.31 ms / 95% 0.38 ms |
| 툴 수직 작업면 | 로봇 바닥면보다 3~6 cm 아래 |
| yaw 범위 | 기준점에서 -50 도 ~ +180 도 |

## C++ HAL

```bash
python tools/gen_cpp_model.py so_arm/so_arm_kinematic.urdf cpp/so_arm_model.hpp   # URDF 바뀔 때만
python tests/gen_golden_fk.py                                                      # FK 기준값
cd cpp && ./build.sh          # 같은 저장소의 control/cpp 를 쓴다 (다른 곳이면 CONTROL_CPP=... 지정)
```

### 구조
```
제어 계층 1 kHz 루프
   │ read_state / send_target  (최신값 슬롯만 만진다, 0.05 us)
ctl::ThreadedHal  ← SoArmHal
   │ poll_once / write_once    (I/O 스레드, 버스 주기 500 Hz)
JointBus
   ├ SimJointBus      가짜 버스 (지금)
   └ FeetechJointBus  실제 서보 (platform/feetech_bus.cpp 이식 예정)
```

### 기동과 안전망
- **준비 자세:** `start()` 안에서 현재 자세(접힌 자세여도)에서 툴 수직 아래 준비 자세
  (`ready_point` 기본 (0.20, 0, -0.04))까지 관절 공간으로 천천히(0.5 rad/s) 옮긴 뒤 제어 루프에 넘긴다.
  접힌 자세는 관절 한계(90%) 밖이라 바로 시작하면 FAULT 이고, 툴이 기운 자세에서 바로 시작하면 첫 IK 가
  손목을 한 번에 50 도 꺾었다. **실기에서 이 이동 경로에 걸리는 물건이 없는지 확인할 것.** 끄려면 `move_to_ready=false`.
- **관절 스텝 제한:** 사이클당 `max_joint_speed`(2 rad/s) × 경과 시간까지만 움직인다. 정상 운전에서는 걸리지 않고,
  걸리면 그만큼만 움직이고 펜을 멈춘 뒤 `ok=false`, `note="joint_step_limit"`.
- **IK 실패:** 팔은 마지막 정상 목표에 두고 펜을 멈춘 뒤 `report_write_error(사유)` → 다음 성공까지 `ok=false`.

### 측정값 (2026-10-08, `./build.sh`)
| 항목 | 값 |
|---|---|
| C++ FK vs placo FK | 위치 차이 3.7e-9 mm (사실상 동일) |
| IK 한 번 (직전 해에서 시작) | 중간 8 us, 95% 10 us |
| 용접선 추종 IK 오차 | 최대 0.01 mm |
| read_state / send_target | 중간 0.1 us 이하 — 1 kHz 루프를 막지 않음 |
| 버스 500 Hz, 상위 1 kHz | 2 초 동안 I/O 오류 0, 추종 오차 최대 0.07 mm |
| 닿지 않는 목표 | `ok=false`, `note="ik_unreachable"` |
| FastLoop + HAL, yaw 한계 | FAULT (`yaw_out_of_range`, 펜 멈춤) → `resume` 성공 |
| 접힌 자세 / 툴 기운 자세에서 기동 | 준비 자세로 이동 후 FAULT 0 |

### `ThreadedHal` 의 실패 사유 처리 (예전 "지수님께 알릴 것")
예전 `ThreadedHal::io_loop` 은 쓰기 실패 사유를 **그 사이클 한 번만** 올렸고, 사유도 항상 `write_failed` 로 덮었다.
그래서 (1) 명령이 갱신되지 않으면 IK 실패가 지워진 채 `ok=true` 로 보였고, (2) 매 틱 명령이 오는 정상 운전에서는
`ik_unreachable` 같은 구체적인 사유가 보이지 않았다. 지금은 `ThreadedHal` 이 `report_write_error()` 로 받은 사유를
**다음 쓰기가 성공할 때까지** 매 상태에 싣는다 (poll_once 가 넣은 로봇 쪽 사유가 있으면 그쪽 우선).
`SoArmHal` 이 따로 붙잡아 두던 코드는 지웠다.

또 IK 실패로 FAULT 가 나면 제어 계층이 FAULT 동안 같은 (못 가는) 목표를 계속 보내 HAL 이 `ok=true` 로 돌아오지 못해
`resume` 이 영원히 실패했다. 지금은 `resume` 이 거부될 때도 유지 목표를 현재 측정 pose 로 옮기므로 다시 부르면 복귀된다.

### 아직 없는 것
- `FeetechJointBus` (실제 서보). `platform/feetech_bus.cpp` 이식 예정. 그리퍼(ID 6)도 같은 sync_write 에 넣는다.
- 측정 과속 정지 (500 Hz 위치 읽기의 양자화 잡음이 약 0.8 rad/s 라 임계값을 실측으로 정해야 한다).
- yaw 범위(-50~180 도)를 제어 계층 검증이 모른다. 범위를 넘으면 FAULT → `resume` 으로 복귀.

## Piper HAL

```bash
cd hal
# 펜 장착(기울기, 길이, 옆 오프셋)이나 그리기 자세가 바뀔 때만
.venv/bin/python tools/piper_pen_tcp.py --pen-tilt-deg 15 --pen-beyond-tip 0.125 --pen-lateral 0 --grip-pitch-deg 60
PYTHONPATH= .venv/bin/python tests/gen_golden_fk_piper.py
cd cpp && ./build.sh
```

### 펜과 그리기 자세
- **TCP = 펜촉.** 손가락 끝에서 펜 방향으로 12.5 cm. 펜은 그리퍼 축에서 바닥 쪽으로 15 도.
  그릴 때(그리퍼를 쥐어 펜이 나올 때) 펜촉은 두 손가락 사이 거의 중심으로 본다 (`--pen-lateral 0`).
  펜이 안 나올 때의 펜촉 위치는 상관없다. 손가락 끝 = gripper_base z 0.1358 m (메시 확인).
- **쿼터니언 (0,0,0,1) = 그리기 자세:** 그리퍼를 정면(+x)에서 60 도 숙인 자세. 이때 펜은 수평에서 75 도 아래.
  SO-arm 도 단위 쿼터니언 = 그리기 자세라서 **같은 상위 명령이 두 로봇에서 같은 뜻**이다.
- **orientation = yaw_only:** 펜촉이 종이에 닿기만 하면 되므로 그리기 자세를 고정하고 수직축 회전(yaw)만 따른다.
- 관절 한계의 90% 만 쓴다 (SO-arm, 다른 Piper 코드와 같은 값).

**왜 그리퍼를 60 도 숙이나.** 그리퍼를 수평 가까이(0~10 도) 두면 펜촉이 종이(받침 0.8 cm)에 **아예 닿지 않는다.**
손목을 그만큼 낮추면 팔뚝이 아래로 기울고, 그리퍼를 다시 수평으로 세우려면 joint5 를 한계(±63 도) 넘게 꺾어야 한다.
종이 면 z = -0.008 에서 펜촉이 닿는 점 수 (x 0.15~0.60, y ±0.25, 2.5x5 cm 격자 198 점, yaw = 목표 방향):

| 그리퍼 숙임 | 펜 기울기 10 도 | 15 도 | 20 도 |
|---|---|---|---|
| 0~10 도 | 0 | 0 | 0~2 |
| 30 도 | 99 | 104 | 111 |
| 50 도 | 183 | 185 | 190 |
| **60 도** | **194** | **195** | **195** |
| 70 도 | 165 | 159 | 155 |
| 80 도 | 80 | 81 | 80 |

60 도가 펜 기울기 10~20 도 전부에서 가장 넓다. 펜 말고 팔의 어느 관절도 종이 면 아래로 내려가지 않는다.

**작업공간** (그리기 자세, yaw 0, 5 cm 격자에서 상자 전체가 닿음): x 0.25~0.50, y ±0.20, z -0.015~+0.03 (종이 면 -0.008).
준비 자세는 펜촉 (0.30, 0, 0.02) — 종이 위 약 3 cm. yaw 를 돌리면 닿는 범위가 줄어든다 (종이 위 (0.30, 0) 에서 ±55 도).

**속도 한계.** 그리기 자세와 yaw 를 고정한 채 펜촉을 옆으로 옮기면, 베이스(joint1)가 도는 만큼 손목(joint4, joint6)이
반대로 돌아 자세를 되돌려야 해서 관절이 빨리 돈다: 관절속도/선속도 최대 14 rad/s per m/s (x 0.25 에서 옆으로),
관절속도/yaw속도 최대 3.1. 그래서 `config/piper.json` 은 v 0.05 m/s, w 0.15 rad/s (관절 최대 약 1.2 rad/s, HAL 안전망 2 rad/s).

**그리퍼(펜 방아쇠)** `eef=1` -> `gripper_closed` 폭 [m] (쥠, 펜 토출), `eef=0` -> `gripper_open` 폭.
기본 0 / 0.07 m 는 자리채움이다. 펜이 나오는 데 필요한 만큼만 쥐고 펴도록 실기에서 맞춘다.

### CAN (`piper_can_bus.hpp`)
- 프로토콜은 `agilexrobotics/piper_sdk` protocol_v2 에서 확인했다 (ID, 빅엔디언, 관절 0.001 도, 그리퍼 0.001 mm).
- 기동: 피드백 확인 -> **현재 각도를 목표로 먼저 보냄** -> 모터 활성(0x471) -> 준비 자세로 천천히.
- 매 주기(200 Hz) 0x151 MOVE J + 0x155~0x157 관절 + 0x159 그리퍼. SDK 예제와 같은 방식.
- 이상 감지: arm_status(비상정지 등), err_code(관절 한계·통신), 모터 foc 상태(과열·과전류·충돌·구속·꺼짐) -> `ok=false`.
- `close()` 에서 모터를 끄지 않는다 (끄면 팔이 떨어진다).
- **실기 미검증.** 순서: `sudo ip link set can0 up type can bitrate 1000000` (또는 piper_sdk 의 `can_activate.sh`)
  -> `./build/piper_can_probe can0 10` 으로 각도가 piper_sdk `piper_read_joint_state.py` 와 같은지, 부호가 맞는지 확인
  -> 그다음 HAL 로 구동.

### 측정값 (2026-10-08, `./build.sh`)
| 항목 | 값 |
|---|---|
| C++ FK vs placo FK (펜촉 TCP) | 위치 차이 2.9e-7 mm |
| IK (직전 해에서 시작) | 중간 12 us, 95% 17 us, 종이 위 선 그리기 오차 최대 0.01 mm |
| 버스 200 Hz, 상위 1 kHz | I/O 오류 0, 추종 오차 최대 0.30 mm (가짜 버스) |
| 접힌 자세(전부 0) 에서 기동 | 준비 자세로 이동 후 FAULT 0 |
| 팔 길이 밖 목표 | FAULT (`ik_joint_limit`, 펜 멈춤) -> `resume` 성공 |
| 같은 명령, SO-arm + Piper 동시 (월드 z=0 = 종이, 받침 차이는 `base_in_world`) | 추종 오차 0.14 / 0.20 mm |
| CAN 인코딩 | 0.2 rad -> `00 00 2C C3`, -0.5 rad -> `FF FF 90 18`, 그리퍼 35 mm -> `00 00 88 B8` |

## Jetson Thor 에서

C++ HAL 은 실행 중에 URDF·메시를 읽지 않고, 필요한 상수는 헤더에 들어 있다.
aarch64 확인: Python 패키지는 hal·control 둘 다 aarch64 휠만으로 설치된다 (`uv pip compile --no-build --python-platform aarch64-manylinux_2_28`).
C++ 은 x86 전용 코드가 없지만 **aarch64 에서 직접 빌드해 보지는 않았다.**

```bash
sudo apt install -y g++ cmake ninja-build libgtest-dev nlohmann-json3-dev   # 제어 계층 C++ 테스트용
# uv: curl -LsSf https://astral.sh/uv/install.sh | sh

# 제어 계층
cd control && ./setup_venv.sh && ./run_tests.sh && ./cpp/run_tests.sh && cd ..

# HAL
cd hal
uv venv --python "$(command -v python3)" --prompt hal-venv .venv
uv pip install --python .venv/bin/python -r requirements.txt   # 펜 TCP 재생성·FK 기준값 생성에만 필요
cd cpp && ./build.sh                                            # SO-arm, Piper 테스트 (로봇 없이)

# Piper 실기 (USB-CAN 이면 보통 can0)
sudo ip link set can0 up type can bitrate 1000000
./build/piper_can_probe can0 10                                 # 읽기만 한다
```
