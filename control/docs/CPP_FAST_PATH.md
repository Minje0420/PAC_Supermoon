# 빠른 경로 C++ 포팅 범위

> **진행 상황** — P1 완료 (2026-09-22). 결과는 §10.

제어 계층을 **느린 경로(Python, 청크가 올 때만)** 와 **빠른 경로(C++, 매 1 ms)** 로 나눈다.
알고리즘은 바꾸지 않는다. 지금 Python 구현이 기준 구현(reference)이고, C++ 은 같은 입력에
같은 출력을 내야 한다.

## 0. 왜 하는가 — 측정 근거

`results/bench.json` (부하 없음, 10 s, SCHED_FIFO 미적용):

| 틱 계산 시간 | p50 | p95 | p99 | p99.9 | max |
|---|---|---|---|---|---|
| Python | 123 µs | 181 µs | **639 µs** | **717 µs** | **3446 µs (오버런)** |

평균은 여유롭지만 꼬리가 1 ms 예산에 붙어 있다. 원인은 GC·임시 배열 할당·인터프리터 오버헤드로,
Python 안에서는 구조적으로 못 없앤다.

**목표 (합격 기준은 §7)**: 틱 계산 p99.9 < 50 µs, max < 200 µs, 1시간 연속, 틱 안 동적 할당 0회.

---

## 1. 경계선

```
                 AI 추론 계층 (별도 프로세스)
                        │ ActionChunk (ZMQ, 3177 B)
                        ▼
┌──────────────── 느린 경로 · Python (비RT, 청크 도착 시) ───────────────┐
│ 수신 버퍼 → 검증(1단계) → anchor 결정 → 증분→절대 궤적 → 검증(2단계)   │
│ 스냅샷/약속 궤적 생성 → AI 로 발행      지연 추정     모니터 JSON 발행  │
└───────┬───────────────────────────────▲──────────────────▲──────────────┘
        │ TrackPlan (seqlock, 최신 우선)  │ FastState          │ PoseHistory
        │ Command   (resume 등)          │ (seqlock, 매 틱)   │ (링버퍼)
        ▼                               │                    │
┌──────────────── 빠른 경로 · C++ (SCHED_FIFO, 1 kHz) ────────┴──────────────┐
│ HAL 읽기 → 이력 기록 → HAL 이상 판정 → 예약 전환 → 시퀀스 재생(보간+블렌딩 │
│ +재생 배율) → 상태기계 → One-Euro → Admittance → 리미터 → EEF 안전값 → HAL 쓰기 │
└──────────────────────────────────────┬─────────────────────────────────────┘
                                       ▼ 목표 EE pose + eef
                                 통신 HAL → 실 로봇
```

**경계를 여기로 긋는 이유**

- 청크 → 절대 궤적 변환(누적 합, exp_so3 64회)과 검증은 **청크당 한 번**이다. 수십 ms 에 한 번이라 Python 이어도 된다.
- 빠른 경로가 받는 것은 **이미 검증된 절대 궤적(knot 배열)** 뿐이다. 그래서 C++ 쪽에 파싱·검증·정책 JSON 코드가 없다.
- 블렌더 reseed 는 C++ 에서 **실제 전환 순간**의 명령 상태로 한다. Python 이 몇 ms 전 상태를 보고 궤적을 만들어도 전환은 불연속 없이 된다.

---

## 2. 모듈별 분류

### C++ 로 옮기는 것 (빠른 경로)

| Python 원본 | 옮길 부분 | 줄 수 | C++ 파일 |
|---|---|---|---|
| `geometry/se3.py` | 전부 (quat 연산, exp/log, slerp, apply_delta_world, pose_minus, pose_interp) | 146 | `geometry/se3.hpp` |
| `trajectory/chunk_track.py` | **`sample()` 과 시간 함수만.** 생성자(누적 변환)는 Python 에 남는다 | ~70 | `trajectory/track.hpp/.cpp` |
| `trajectory/blender.py` | reseed / step / apply / apply_vel | 168 | `trajectory/blender.hpp/.cpp` |
| `trajectory/rate_scaler.py` | 전부 | 50 | `trajectory/rate_scaler.hpp` |
| `trajectory/player.py` | schedule / _do_switch / tick / sync_cmd / hold_pose. **predict 는 제외** | ~120 | `trajectory/player.hpp/.cpp` |
| `state/mode.py` | 전부 | 90 | `state/mode.hpp` |
| `state/pose_history.py` | push 만 (sample 은 Python 이 공유메모리에서 읽어서 한다) | ~20 | `state/pose_history.hpp` |
| `signal/one_euro.py` | 전부 | 96 | `signal/one_euro.hpp` |
| `signal/limits.py` | 전부 | 78 | `signal/limiter.hpp` |
| `compliance/admittance.py` | 전부 | 72 | `compliance/admittance.hpp` |
| `hal_client/base.py`, `sim_hal.py` | 인터페이스 + 시뮬레이터 | — | `hal/hal.hpp`, `hal/sim_hal.hpp/.cpp` |
| `loop/rt_loop.py` | `tick()` 의 1~8단계, `_check_hal_health`, `resume`, `setup` | ~200 | `loop/fast_loop.hpp/.cpp` |
| `loop/clock.py` | RTClock (clock_nanosleep ABSTIME + 짧은 spin) | — | `loop/rt_clock.hpp` |

합계 Python 약 1,200줄 → C++ 약 1,500~2,000줄 + 테스트.

### Python 에 남는 것 (느린 경로)

| 모듈 | 이유 |
|---|---|
| `ingest/` (receive_buffer, validator, anchor_resolver) | 청크당 1회. 정책마다 규칙이 바뀌어 Python 이 고치기 쉽다 |
| `chunk_track.py` 생성자 | 증분 → 절대 knot 변환. 결과를 TrackPlan 으로 보낸다 |
| `policy.py`, `config/*.json` | 설정 |
| `protocol/`, `transport/` | ZMQ·코덱. AI 계층과의 규약은 **바뀌지 않는다** |
| `state/snapshot.py`, `player.predict` | 30 Hz. FastState 의 블렌더 상태 + 자기가 보낸 궤적으로 똑같이 계산할 수 있다 |
| `state/latency_monitor.py` | 청크 도착 통계. jitter 값만 C++ 로 넘긴다 (필터 cutoff 용) |
| `metrics/`, 모니터 JSON, 텔레메트리 CSV | 관찰용. C++ 은 숫자만 공유메모리에 쓴다 |

### 남기되 역할이 바뀌는 것

- **`loop/rt_loop.py` 의 `ControlLoop`** — 지우지 않는다. 순수 Python 모드(시뮬·테스트·골든 데이터 생성)로 계속 쓴다.
  `run_live.py --fast py|cpp` 로 고른다.
- **테스트 43개** — 그대로 Python 기준 구현을 검증한다. C++ 은 §6 골든 테스트로 이 구현과 대조한다.

---

## 3. 공유메모리 규약 (Python ↔ C++)

전송은 POSIX shm + seqlock (writer 1개, reader 는 최대 4회 재시도 후 "새 값 없음"으로 처리).
`platform/include/pac/seqlock.hpp`, `spsc_ring.hpp`, `rt_utils.hpp` 와 같은 방식이다.
`platform/` 은 이 저장소에서 gitignore 대상이므로 **링크하지 않고 필요한 헤더만 복사**해 온다.

정의는 두 곳에 똑같이 둔다: `cpp/include/ctl/ipc/layout.hpp` ↔ `control_layer/fastpath/layout.py`.
바뀌면 `CTL_LAYOUT_VERSION` 을 올리고, 기동 시 양쪽이 대조한다.

| 채널 | 방향 | 주기 | 내용 | 크기 |
|---|---|---|---|---|
| `/ctl_plan` | Py → C++ | 청크 채택 시 | **TrackPlan** (아래) | 약 5.3 KB |
| `/ctl_cmd` | Py → C++ | 드물게 | resume, reset, 필터 jitter_ms, 정책 전환 | < 64 B |
| `/ctl_state` | C++ → Py | 매 틱 | **FastState** (아래) | 약 400 B |
| `/ctl_history` | C++ → Py | 매 틱 | 측정 pose 링버퍼 2000칸 × (t_ns + p3 + q4) | 128 KB |

### TrackPlan (느린 경로가 만든 "재생할 궤적")

| 필드 | 형식 | 비고 |
|---|---|---|
| seq_id, snap_id, policy_id | u32 | |
| epoch | u32 | **Python 이 이 궤적을 만들 때 본 epoch.** 규칙은 아래 |
| t_obs_ns, t_recv_ns | i64 | E2E 지연 측정용 (C++ 이 실제 전환 시각을 FastState 에 남긴다) |
| anchor_time_ns, dt_ns, switch_time_ns | i64 | switch_time = max(now, anchor_time) 을 Python 이 계산 |
| n | u32 | ≤ 64 |
| pos[65][3], quat[65][4] | f64 | 누적 절대 knot (knot 0 = anchor) |
| ang[64][3] | f64 | knot 간 각속도 (Python 이 이미 계산함) |
| eef[65] | u8 | |
| blend_mode, tau_s, max_corr_speed, max_corr_ang_speed, safe_eef | | 정책에서 이 궤적에 필요한 값만 |

C++ 은 이 슬롯을 매 틱 seqlock 으로 확인하고, 새 seq_id 면 `pending` 으로 둔다 (Python 의 `schedule` 과 같은 최신 우선).

**epoch 규칙** — epoch 이 다르다고 버리지는 않는다. DRAINING 진입만으로도 epoch 이 오르는데, 그 사이
1 ms 차이로 만든 궤적을 버리면 AI 가 늦을 때 오히려 복구가 늦어진다 (약속이 깨진 경우의 처리는 느린 경로의
anchor 정책이 이미 한다). 대신 **FAULT 복귀(resume) 이전 epoch 으로 만든 궤적**만 버린다.
FAULT 중에 도착한 궤적도 버린다.

### FastState (빠른 경로가 매 틱 내놓는 값)

| 묶음 | 필드 | 누가 쓰나 |
|---|---|---|
| 시각 | tick, t_ns | 모두 |
| 명령 | cmd_pose(7), cmd_lin(3), cmd_ang(3), cmd_eef | validator(간극 검사), anchor(restart_from_now) |
| 측정 | meas_pose(7), meas_t_ns, hal_ok, hal_bad, stale_ticks | 모니터 |
| 상태기계 | mode, epoch, t_mode_enter_ns | anchor(epoch 검사), 스냅샷 |
| 재생 | track_seq, play_t_ns, rate, remaining_s, n_switch | 스냅샷 predict |
| 블렌더 | e_p, de_p, e_w, de_w, tau_s, blend_mode | 스냅샷 predict (해석해 감쇠) |
| 전환 | last_switch_seq, last_switch_t_ns | metrics E2E (t_obs → **실제 전환**) |
| 하류 | filt_mm, adm_mm, limiter_clamped | 모니터 |
| 성능 | last_period_ns, last_compute_ns, overruns | metrics |

성능 샘플은 FastState 의 최신값으로는 부족하다(누락). 매 틱 (t_wake, compute_ns) 를
SPSC 링(`/ctl_perf`, 8192칸)에 넣고 Python metrics 가 비운다. 링이 차면 버리고 dropped 를 센다.

---

## 4. C++ 파일 구성

Python 폴더 구조를 그대로 따른다. 구조도를 그릴 때 두 쪽이 같은 모양이 되도록.

```
control/cpp/
├── CMakeLists.txt              # C++17, 외부 의존성 없음 (테스트만 gtest, nlohmann-json)
├── include/ctl/
│   ├── geometry/se3.hpp        # Pose, quat, exp/log, slerp  (header-only)
│   ├── trajectory/
│   │   ├── track.hpp           # TrackPlan 을 감싸 sample() 제공
│   │   ├── blender.hpp
│   │   ├── rate_scaler.hpp
│   │   └── player.hpp
│   ├── signal/one_euro.hpp, limiter.hpp
│   ├── compliance/admittance.hpp
│   ├── state/mode.hpp, pose_history.hpp
│   ├── hal/hal.hpp, sim_hal.hpp
│   ├── ipc/layout.hpp, seqlock.hpp, spsc_ring.hpp, shm.hpp
│   └── loop/fast_loop.hpp, rt_clock.hpp, rt_utils.hpp
├── src/                        # 위 헤더 중 긴 것의 .cpp
├── apps/ctl_fast.cpp           # 실행 파일: 설정 JSON 로드 → shm 생성 → RT 스레드
└── tests/
    ├── test_golden.cpp         # §6
    └── test_no_alloc.cpp       # 틱 안 malloc 0회

control/control_layer/fastpath/   # Python 쪽 짝
├── layout.py                   # layout.hpp 와 같은 struct 정의
├── plan_writer.py              # ChunkTrack → TrackPlan 기록
├── state_reader.py             # FastState / 이력 / perf 링 읽기
└── slow_loop.py                # 느린 경로 루프 (ingest + 스냅샷 + 모니터)
```

설정은 지금 쓰는 `LoopConfig` 값과 `config/robot/*.json` 을 C++ 이 기동 시 한 번 읽는다
(RT 스레드 시작 전, 할당 허용 구간).

---

## 5. 옮길 때 틀리기 쉬운 곳

C++ 결과가 Python 과 어긋나는 원인이 될 곳들. 골든 테스트가 잡겠지만 미리 적어 둔다.

| 위치 | 함정 | 대응 |
|---|---|---|
| `player.tick` `int(round(rate*dt/NS))` | Python `round` 는 **짝수 반올림**, `std::llround` 는 0에서 먼 쪽 | `std::nearbyint` (기본 FE_TONEAREST) |
| `chunk_track.sample` eef | `ceil(u_c - 1e-9)` 의 epsilon | 그대로 옮긴다 |
| `slerp`, `log_so3` | 쿼터니언 부호(최단 경로) 처리, 작은 각도 분기 | se3.py 의 분기 조건을 한 줄씩 대응 |
| `mode.frozen` | **이전 틱**의 모드로 재생 정지 여부를 정한다 | tick 순서를 바꾸지 않는다 |
| 리미터 → `sync_cmd` | **클램프된 틱에만** 되먹인다 (무조건 되먹이면 추종이 죽는다) | rt_loop.py 주석 참고 |
| `np.clip`, `max(x, 1e-9)` 류 | 0 나누기 방지 상수 | 값까지 같게 |
| 쿼터니언 순서 | Eigen `Quaterniond` 생성자는 (w,x,y,z), 저장은 (x,y,z,w) | 규약은 (x,y,z,w). Eigen 쿼터니언을 쓰지 말고 `std::array<double,4>` 로 직접 구현 |
| 할당 | `Eigen::VectorXd`, `std::vector` push, 예외, 로그 | 고정 크기 타입만 (`Vector3d`, `std::array`) |

---

## 6. 검증 — 골든 테스트

1. `tools/export_golden.py`: Python `ControlLoop` 를 `SimClock` + `SimHal` 로 돌리면서
   틱마다 **입력**(측정 state, 그 틱에 들어온 TrackPlan, cmd)과 **출력**(HAL 로 간 pose/eef, mode, epoch, 블렌더 상태)을 기록.
2. C++ `test_golden` 이 같은 입력을 넣고 출력을 비교. 허용 오차 위치 1e-9 m, 자세 1e-9 rad, 이산값은 완전 일치.
   골든을 뽑을 때 Python 의 삼각함수·norm 을 C libm·순차 합으로 바꿔서 돌린다 (§10 참고, `--math numpy` 로 끌 수 있다).
3. 시나리오:
   - 사용자 예시 — x +5 진행 중 x=3 에서 추론 시작, y +3 도착 → (3,3) 수렴
   - 곡선 추종 (`run_sim --curve`)
   - AI 중단 → DRAINING → HOLDING → FAULT
   - HAL ok=False 3회 / t_ns 50 ms 정체 → FAULT, resume
   - 리미터 포화 구간 (sync_cmd 경로)
   - body_relative 정책 (restart_from_now)

Python 쪽 기존 테스트 43개는 그대로 둔다. 골든 파일은 Python 이 바뀔 때마다 다시 뽑는다.

---

## 7. 합격 기준

| 항목 | 기준 | 측정 |
|---|---|---|
| 동등성 | 골든 시나리오 전부 오차 이내 | `test_golden` |
| 무할당 | RT 틱 안 malloc/free 0회 | `test_no_alloc` (malloc 훅 카운터) |
| 계산 시간 | p99.9 < 50 µs, max < 200 µs | `bench.py` 확장, 1시간 |
| 주기 | ±100 µs 달성률 ≥ 99.99% | 같음 |
| 부하 내성 | 느린 경로 프로세스에 `thread-py` 부하를 걸어도 위 기준 유지 | GIL 이 빠른 경로에 영향 없음을 보인다 |
| 조건 | SCHED_FIFO 80, mlockall, 전용 CPU 1개 | RT 권한은 사용자가 실행 |

---

## 8. 단계

| 단계 | 내용 | 끝났다는 기준 |
|---|---|---|
| P0 | §3 레이아웃 확정, `layout.hpp` ↔ `layout.py` 작성, 크기·오프셋 대조 테스트 | 양쪽 sizeof/offset 일치 |
| P1 | §2 알고리즘 포팅 (IPC·RT 없이 순수 함수) + 골든 테스트 | 시나리오 6개 통과 |
| P2 | `fast_loop` + `sim_hal` + shm, Python `slow_loop`, `run_live --fast cpp`, 모니터가 shm 에서 읽기 | 웹 모니터에서 Python 모드와 같은 궤적 |
| P3 | RT 강화 (SCHED_FIFO, mlock, prefault, CPU 고정) + 벤치 | §7 기준 |
| P4 | 실로봇 HAL (아래 미결 사항) | SO-101 에서 도포선 추종 |

P1 까지는 RT 권한도 로봇도 필요 없다.

---

## 9. 통합 결정 (2026-09-22)

`platform/` 은 9월 15일에 만든 **미션 4 전체 프로토타입**이다 (AI 노드 + `pac_rt` 1 kHz 관절 제어기 + HAL 백엔드).
HAL 담당자가 만드는 것이 아니다. 지금 구조에서는 제어 계층(이 폴더)이 상위 제어기이고, `platform` 은
HAL 담당자가 **가져다 쓸 수 있는 부품**의 출처다 (Feetech 버스, URDF 모델·FK·IK, rt_utils, 공유메모리).

| # | 항목 | 결정 |
|---|---|---|
| 1 | 프로세스 구조 | **RT 프로세스 하나.** 빠른 경로(`FastLoop`)가 1 kHz 루프를 갖고, HAL 은 같은 프로세스 안의 C++ `HalClient` 구현으로 붙는다. 블로킹 I/O 는 HAL 내부 스레드 + 최신값 슬롯 (`feetech_backend` 의 I/O 스레드 방식). 1 kHz 루프를 두 개 잇지 않는다. |
| 2 | 안전 역할 분담 | 제어 계층 = **EE 공간 궤적 품질** (감속·대기·펌프 OFF·EE 속도 한계). HAL = **관절 공간 보호** (관절 한계, 측정 과속 정지, 서보 이상 → `ok=False`). 속도 한계는 제어 계층 한 곳에서 정하고 HAL 쪽은 그보다 넉넉히 둔다 (두 리미터가 다르게 자르면 재생기 동기가 깨진다). `pac_rt` 의 `RtController` 기능(처짐 보상, 과속 정지 등)은 쓰게 되면 HAL 쪽으로 간다. |
| 3 | 자세 | 5축(SO-101)이라 6D 전체는 못 맞춘다. **툴 축 방향 + 진행 방향 yaw** 를 맞추는 IK 를 HAL 쪽에 둔다 (`platform` IK 는 위치만 풀므로 확장 필요). AI 의 회전 delta 도 이 범위로 제한한다. |
| 4 | EEF 신호 | **그리퍼 서보 채널.** 작업이 실리콘 도포에서 3D 펜으로 선 그리기로 바뀌었다. `eef=1` 이면 HAL 이 그리퍼를 쥐고(URDF `gripper` 5.236 rad) 펜이 토출된다, `eef=0` 이면 편다. 각도는 `SoArmHalParams` (`hal/cpp/so_arm_hal.hpp`). |
| 5 | 로봇 쪽 갱신 주기 | **읽기·쓰기 모두 500 Hz 로 결정** (HAL `control_period_ns = 2 ms`). 버스 실측 약 800 Hz(읽기+쓰기 추정), 현재 설정 200 Hz (아래). 제어 계층은 1 kHz 를 유지하고 HAL 이 버스 주기로 최신값을 보내는 다중 주기 구조로 간다. HAL 은 `RobotState.t_ns` 에 **버스에서 실제로 읽은 시각**을 넣어야 한다. |
| 6 | AI 입출력 형식 | **보류.** AI 쪽이 만들어 오는 출력을 보고 정한다. |

HAL 담당자에게 확인받을 것: 1 (같은 프로세스의 C++ `HalClient` 로 구현), 3 (IK 확장), 4, 5.

**반영한 곳** (1~3)
- 1: `cpp/include/ctl/hal/hal.hpp` 에 `capabilities()`·`note` 추가, HAL 뼈대 `hal/threaded_hal.hpp`
  (최신값 슬롯 + I/O 스레드, TODO 3개), `apply_capabilities(FastConfig&, caps)`. 테스트 `ThreadedHal.*`, `Capabilities.*`.
- 2: `HAL_INTERFACE.md` §6 (안전 분담, HAL 리미터는 선언값보다 넉넉히), 체크리스트.
- 3: `RobotCapabilities.orientation` (`full` / `yaw_only` / `position_only`, Python·C++).
  Python 수신 단계 `ChunkValidator.project_rotation` 이 못 맞추는 회전 성분을 걷어낸다
  (스텝당 0.01 rad 이하면 0 으로, 넘으면 `rot_axis_unsupported` 로 거부). `config/robot/example_so101.json` = `yaw_only`.
  HAL 쪽 yaw_only IK 는 HAL 담당 (HAL_INTERFACE.md §3-5).

### Feetech 버스 주기에 대해

- 200 Hz 는 `platform` 백엔드의 설정값(`bus_hz`, 프로파일 기본 200, 최대 1000 까지 허용)이다.
  Feetech SDK 를 쓰지 않고 자체 구현(`feetech_bus.cpp`)이라 SDK 제한도 아니다.
- 실제 상한은 하드웨어·프로토콜에서 온다: 반이중 시리얼(1 Mbps, STS3215 최대)에 요청→응답 방식이라
  서보 수에 비례해 시간이 든다. **실측 (2026-09-22, SO-101 리더, 서보 6개, CH343, 읽기 전용, 연속 3000회 × 2번):**

  | 트랜잭션 | 평균 | p99 | max | 환산 |
  |---|---|---|---|---|
  | sync_read 위치 (2 B × 6) | 0.91 ms | 0.96 ms | 1.09 ms | 1.1 kHz |
  | sync_read 위치+속도+부하 (6 B × 6) | 1.15 ms | 1.19 ms | 1.40 ms | 870 Hz |
  | 개별 read × 6 | 1.70 ms | 1.75 ms | 1.78 ms | 590 Hz |
  | sync_read 서보 1개 | 0.30 ms | 0.35 ms | 0.36 ms | 3.3 kHz |

  - 서보 응답 지연(Return Delay) 레지스터는 6개 모두 0. 실패 0회.
  - 선로 전송 시간(바이트당 10 µs)만으로 위치 sync_read 는 약 0.63 ms, 나머지 약 0.28 ms 가 USB 왕복·서보 처리.
    서보 하나 늘 때마다 약 0.12 ms.
  - sync_write(목표 위치 6개, 응답 없음)는 쓰기라서 재지 않았다. 선로 시간 약 0.26 ms → 읽기+쓰기 한 주기
    **약 1.2 ms (≈ 800 Hz) 로 추정**.
  - 결론: **200 Hz 는 보수적인 설정값이고, 버스는 약 800 Hz 까지 된다. 6축을 매 1 ms 읽고 쓰는 1 kHz 는
    한 버스로는 약간 모자란다.** 선택지: 쓰기 1 kHz + 읽기 500 Hz 번갈아(평균 약 0.75 ms), 또는 읽기·쓰기 모두 500 Hz.
    어느 쪽이든 서보 내부 위치 제어가 따로 돌기 때문에 추종 품질에는 충분할 것으로 본다 (HAL 담당자와 결정).
- 미션 4 의 "기본 목표 제어주기 1 ms" 는 **상위제어 플랫폼의 제어 루프** 기준이고, 대상은 "실 로봇 또는 시뮬레이터"다.
  산업용 로봇도 상위 제어기가 1~4 ms 로 목표를 주고 드라이브가 내부에서 더 빠르게 돈다. 그래서
  - 1 kHz·지터 수치는 제어 계층 루프에서 잰다 (시뮬레이터 HAL 로 끝까지 1 kHz 시연 가능).
  - 실기(SO-101) 시연에서는 "상위 1 kHz / 서보 버스 N Hz" 를 같이 밝힌다.

---

## 10. P1 결과 (2026-09-22)

### 만든 것

```
cpp/
├── CMakeLists.txt                 C++17, 의존성 없음 (테스트만 gtest + nlohmann-json)
├── run_tests.sh                   골든 생성 -> 빌드 -> 테스트
├── include/ctl/
│   ├── geometry/se3.hpp           quat·exp/log·slerp·pose 연산 (Eigen 안 씀)
│   ├── trajectory/track.hpp       TrackPlan(고정 크기 POD) + Catmull-Rom/slerp 샘플링
│   ├── trajectory/blender.hpp     오프셋 동역학
│   ├── trajectory/rate_scaler.hpp
│   ├── trajectory/player.hpp      궤적 슬롯 2개 (전환은 인덱스만 바꿈, 복사 없음)
│   ├── signal/one_euro.hpp, limiter.hpp
│   ├── compliance/admittance.hpp
│   ├── state/mode.hpp, pose_history.hpp
│   ├── hal/hal.hpp                HalClient 인터페이스
│   └── loop/fast_loop.hpp         한 틱 조립
├── src/                           track / blender / player / fast_loop .cpp
└── tests/
    ├── test_units.cpp             반올림 규칙, se3, 궤적 샘플링, 사용자 예시
    ├── test_golden.cpp            Python 기준 구현과 대조 (CTL_GOLDEN_TRACE=a,b 로 구간별 차이 출력)
    └── test_no_alloc.cpp          tick() 안 malloc 0 회 + 계산 시간
tools/export_golden.py             Python 쪽 골든 데이터 생성
```

### 검증

| 시나리오 | 틱 | 궤적 | 거치는 경로 | 최대 차이 |
|---|---|---|---|---|
| user_example | 1,500 | 2 | 사용자 예시 (3,3) 수렴, 건너뛰기 | 0 |
| curve_tracking | 4,000 | 37 | 곡선·yaw 회전·측정 노이즈·지터·누락 | 0 |
| ai_stop_fault | 3,800 | 12 | DRAINING → HOLDING → FAULT, 펌프 OFF | 0 |
| hal_fault_resume | 4,500 | 40 | ok=False·시각 정지 → FAULT → resume ×2, Admittance 켜짐 | 0 |
| limiter_saturation | 3,000 | 24 | 리미터 포화 2,873 틱 (sync_cmd 되먹임) | 0 |
| relative_restart | 3,000 | 27 | 정책 2 (restart_from_now) | 0 |

- 무할당: 20,000 틱 (궤적 167개, FAULT·resume 포함) 동안 malloc 0 회.
- 계산 시간 (참고, 일반 프로세스·RT 설정 없음): p50 0.30 µs, p99.9 0.42 µs, max 약 10 µs.
  Python 은 같은 일에 p50 123 µs, p99.9 717 µs. §7 의 합격 기준(p99.9 < 50 µs)은 P3 에서 SCHED_FIFO 로 다시 잰다.

### 포팅하면서 알게 된 것

1. **수학 라이브러리 차이가 리미터에서 증폭된다.** 처음에는 곡선 시나리오에서 자세가 최대 2e-5 어긋났다.
   원인은 알고리즘이 아니라 numpy 의 SIMD 삼각함수·BLAS norm 과 C libm 의 1 ulp(1e-16) 차이였다.
   리미터가 포화된 구간에서 회전 속도를 `log(q)/dt` 로 구하며 1000 배로 키우고, 그 값이
   `sync_cmd` → 다음 전환의 reseed 로 되먹여져 1e-6 rad 까지 커졌다가 다시 줄어든다.
   Python 끼리도 수학 함수만 바꾸면 클램프 횟수가 985 ↔ 990 으로 달라질 만큼 민감하다.
   골든을 뽑을 때 Python 쪽 삼각함수를 libm 으로, norm 을 순차 합으로 바꾸자 **차이가 정확히 0** 이 됐다.
   → 알고리즘은 같다. 물리적으로 의미 있는 크기는 아니지만(µrad), 리미터 포화 구간이 수치적으로
   민감하다는 것은 기억해 둘 것.
2. **Python `round` 는 짝수 반올림.** `play_t += round(rate*dt/NS)` 를 `llround` 로 옮기면 틀린다. `nearbyint` 사용.
3. **거부된 청크가 safe_eef 를 바꾸던 버그** (Python). `active_policy_id` 를 검증 전에 바꾸고 있었다.
   C++ 에는 채택된 궤적만 넘어오므로 차이가 드러났다. Python 쪽을 채택 후로 옮겼다.
4. **궤적 끝에서 조금 모자라게 멈춘다** (원래 설계, 양쪽 동일). 남은 시간이 t_exhausted(5 ms) 아래면
   소진으로 보고 감속하므로, 마지막 knot 에 수십 µm~0.2 mm 못 미친 채 멈춘다. 다음 청크가 계속 오는
   정상 운전에서는 드러나지 않는다. 마지막 점까지 정확히 가야 하는 작업이면 t_exhausted 를 줄이거나
   HOLDING 진입 시 끝 knot 으로 수렴시키는 처리가 필요하다.

### 다음 (P2)

- 공유메모리 레이아웃 (`/ctl_plan`, `/ctl_state`, `/ctl_history`, `/ctl_perf`) — `layout.hpp` ↔ `layout.py`
- `apps/ctl_fast.cpp` + C++ SimHal, Python `slow_loop.py`, `run_live.py --fast cpp`
- §9 의 4·5 번을 HAL 담당자와 정한 뒤 시작
