# HAL (SO-arm + GoPro)

## 폴더
- `so_arm/yaw_only_ik.py` : **툴 수직 아래 + yaw 추종 IK** (제어 계층의 `orientation="yaw_only"` 규약을 지킨다)
- `so_arm/ik_solver_v7.py` : 민제님 원본 IK (yaw 자유). 비교용으로 남겨둠. import 한 줄만 `placo_fk` 로 바꿈
- `so_arm/placo_fk.py` : LeRobot FK 부분만 떼어낸 것 (lerobot 전체 설치 불필요)
- `so_arm/so_arm_kinematic.urdf` : 3D 모양 파일을 뺀 계산 전용 URDF (FK 결과 동일)
- `so_arm/make_kinematic_urdf.py` : 위 파일을 만드는 스크립트
- `config/so_arm.json` : RobotCapabilities 초안
- `tests/ik_roundtrip.py` : 민제님 원본 IK 왕복 테스트
- `tests/test_yaw_only_ik.py` : yaw_only IK 검증 (작업공간 / yaw 범위 / 용접선 / 시간)

- `cpp/so_arm_kinematics.hpp` : C++ FK + yaw_only IK (외부 라이브러리 없음)
- `cpp/so_arm_hal.hpp` : `ctl::ThreadedHal` 상속 HAL 본체 + 버스 인터페이스 + 가짜 버스
- `cpp/so_arm_model.hpp` : URDF 에서 뽑은 기구 사슬 상수 (자동 생성)
- `so_arm/gen_cpp_model.py` : 위 헤더 생성기
- `cpp/test_so_arm_hal.cpp`, `cpp/build.sh` : C++ 검증
- `tests/gen_golden_fk.py` : C++ FK 대조용 기준값 생성

## 실행
```bash
cd hal
python3 -m venv .venv            # 또는 conda activate pac-hal
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python tests/test_yaw_only_ik.py
```

## 자세 규약 (제어 계층과 공유)
- 툴이 수직 아래를 향하는 자세 = 쿼터니언 **(0,0,0,1)**. 거기에 월드 z 회전(yaw)만 얹는다.
- HAL 은 목표 쿼터니언에서 yaw 만 뽑아 쓰고 기울기는 버린다.
- yaw 를 못 만들면(wrist_roll 한계) `ok=False`, `note="yaw_out_of_range"`.

## 측정값 (2026-09-23, 파이썬 기준)
| 항목 | 값 |
|---|---|
| 용접선 추종 위치 오차 | 중간 0.11 mm / 최대 0.30 mm |
| 자세 오차 | 최대 0.014 도 |
| IK 한 번 | 중간 0.45 ms / 95% 0.51 ms |
| 툴 수직 작업면 | 로봇 바닥면보다 3~6 cm 아래 |
| yaw 범위 | 기준점에서 -50 도 ~ +180 도 |

## C++ HAL

```bash
python so_arm/gen_cpp_model.py so_arm/so_arm_kinematic.urdf cpp/so_arm_model.hpp   # URDF 바뀔 때만
python tests/gen_golden_fk.py                                                      # FK 기준값
cd cpp && CONTROL_CPP=../../PAC_Supermoon/control/cpp ./build.sh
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

### 측정값 (2026-09-23)
| 항목 | 값 |
|---|---|
| C++ FK vs placo FK | 위치 차이 3.7e-9 mm (사실상 동일) |
| IK 한 번 | 중간 **7.2 us** (파이썬 450 us → 약 60배) |
| 용접선 추종 오차 | 최대 0.30 mm |
| read_state / send_target | 중간 0.05 us — 1 kHz 루프를 막지 않음 |
| 버스 500 Hz, 상위 1 kHz | 2 초 동안 I/O 오류 0, 추종 오차 최대 0.36 mm |
| 닿지 않는 목표 | `ok=false`, `note="ik_unreachable"` |

### 지수님께 알릴 것
`ThreadedHal::io_loop` 의 `pending_note` 는 **그 사이클 한 번만** 올라간다. 제어 계층이 매 틱
명령을 보내는 정상 상황에서는 문제없지만, 명령이 한동안 갱신되지 않으면 IK 실패가 지워진 채
`ok=true` 로 보인다. 그래서 `SoArmHal` 쪽에서 IK 실패를 **성공할 때까지 붙잡아** 두도록 했다.
