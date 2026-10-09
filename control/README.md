# PAC2026 제어 계층

AI 추론 계층(불규칙, 수십~수백 ms 지연)과 실로봇(1 kHz) 사이에서
**끊기지 않는 목표 EE pose 를 만들어내는 계층**.

핵심 문제는 하나다: **이미 지나간 시점을 기준으로 만든 명령을 현재 시간축에 다시 배치하는 것.**

---

## 폴더 구조 (= 구조도 블록)

각 폴더가 다이어그램의 블록 하나에 대응한다.

```
control/
├── control_layer/
│   ├── protocol/          규약: 메시지 정의 + 바이너리 코덱
│   │   ├── messages.py        ActionChunk / StateSnapshot / CommitTrajectory
│   │   ├── chunk_codec.py     AI -> 제어  (고정 크기 3177 byte)
│   │   └── snapshot_codec.py  제어 -> AI  (고정 크기 3695 byte)
│   ├── transport/         통신: 같은 PC / 다른 PC 를 같은 코드로
│   │   ├── base.py            Receiver / Publisher 인터페이스
│   │   ├── zmq_transport.py   ZeroMQ PUB/SUB + CONFLATE (ipc:// 또는 tcp://)
│   │   ├── loopback.py        같은 프로세스 전달 (테스트용, 의존성 없음)
│   │   └── mailbox.py         단일 슬롯 버퍼 ("이전 값 폐기, 마지막 값 기억")
│   ├── ingest/            수신 버퍼 + 검증 + anchor 결정
│   │   ├── receive_buffer.py  디코드 -> 1차 검증 -> mailbox  (비RT 스레드)
│   │   ├── validator.py       유효성 / 범위 / 시간 검증
│   │   └── anchor_resolver.py 증분 delta 의 출발점 결정 + 약속 이행 검사
│   ├── trajectory/        시퀀스 보간 + 재생  ★ 지연 보정의 본체
│   │   ├── chunk_track.py     증분 -> 누적 절대 궤적, Catmull-Rom + slerp 샘플링
│   │   ├── blender.py         ★ 전환 보간 (오프셋 동역학)
│   │   ├── rate_scaler.py     버퍼 고갈 시 시간축을 늘려 감속
│   │   └── player.py          시간 정렬 + 전환 시점 + 재생
│   ├── signal/            노이즈 필터링 (적응 제어 및 신호처리)
│   │   ├── one_euro.py        속도 적응형 필터 (떨림 vs 지연 절충)
│   │   └── limits.py          속도/가속도 리미터 (마지막 안전망)
│   ├── state/             상태 관리 + AI 계층 피드백
│   │   ├── pose_history.py    측정 pose 링버퍼 (t_obs 로 조회)
│   │   ├── mode.py            TRACKING / DRAINING / HOLDING / FAULT + epoch
│   │   ├── latency_monitor.py 추론 지연 EMA / p95 / 지터 추정
│   │   └── snapshot.py        약속 궤적 발행 + 스냅샷 등록부
│   ├── compliance/
│   │   └── admittance.py      접촉력 흡수 (힘 추정 없으면 통과)
│   ├── hal_client/        통신 HAL 계층과의 경계  → docs/HAL_INTERFACE.md
│   │   ├── base.py            HalClient 인터페이스 + RobotState / RobotCapabilities
│   │   ├── template_hal.py    새 로봇 스텁 (Python, 시뮬·검증용. 실로봇은 cpp/.../threaded_hal.hpp)
│   │   └── sim_hal.py         가짜 로봇 (추종 지연 + 노이즈)
│   ├── loop/
│   │   ├── rt_loop.py         ★ 1 kHz 메인 루프 (모든 블록 조립)
│   │   ├── clock.py           주기 클럭 (RTClock / SimClock) + SCHED_FIFO
│   │   └── telemetry.py       틱 로그 CSV + 요약 통계
│   ├── geometry/se3.py    SE(3) 연산 (회전 벡터, 쿼터니언, slerp)
│   └── policy.py          청크 해석 정책 (task json 로드)
├── config/
│   ├── chunk_policy.json      task 별 정책 테이블
│   └── robot/example_so101.json  로봇 사양 예시 (HAL 이 읽어 capabilities 로 돌려준다)
├── cpp/                       ★ 빠른 경로 C++ 포팅 (P1: 알고리즘 + 골든 테스트) → docs/CPP_FAST_PATH.md
│   ├── include/ctl/           control_layer 와 같은 폴더 구조 (geometry / trajectory / signal / ...)
│   ├── src/                   track / blender / player / fast_loop
│   ├── tests/                 단위 · 골든(Python 대조) · 무할당
│   └── run_tests.sh
├── docs/
│   ├── HAL_INTERFACE.md       HAL 구현자용 규약 문서
│   ├── CPP_FAST_PATH.md       C++ 포팅 범위 · 공유메모리 규약 · 진행 상황
│   └── PRESENTATION_NUMBERS.md 발표용 수치와 표현 (측정 조건 포함)
├── tools/
│   ├── fake_ai_node.py        가짜 AI (지연 + 지터 + 누락)
│   ├── run_sim.py             전체 파이프라인 시뮬레이션
│   ├── demo_scenario.py       전환 보간 알고리즘 데모
│   └── export_golden.py       C++ 골든 테스트용 기준 데이터 생성
└── tests/                     45 개
```

## 데이터 흐름

```
   [AI 추론 계층]                      [제어 계층]                        [HAL]
        │                                  │                               │
        │  ActionChunk (증분 EEF delta)     │                               │
        ├─────────────────────────────────▶ receive_buffer (mailbox)        │
        │                                  │  └ validator (1차)             │
        │                                  ▼                               │
        │                          anchor_resolver ──▶ pose_history         │
        │                                  │       └─▶ snapshot registry    │
        │                                  ▼                               │
        │                            chunk_track (증분→누적 절대 궤적)       │
        │                                  │  └ validator (2차: 작업공간/간극)│
        │                                  ▼                               │
        │                              player ──┬── rate_scaler (감속)      │
        │                            (시간정렬)  └── blender (전환 보간) ★   │
        │                                  ▼                               │
        │                            one_euro ─▶ admittance ─▶ limits       │
        │                                  │                               │
        │                                  ├───── 목표 EE pose + EEF ──────▶│
        │                                  │                               │
        │  StateSnapshot                   │◀──── 측정 pose (FK 결과) ──────┤
        │  (측정 pose + 약속 궤적 + 지연추정) │                               │
        │◀─────────────────────────────── snapshot publisher                │
```

---

## 규약 요약

### AI -> 제어: ActionChunk

| 필드 | 뜻 |
|---|---|
| `seq_id` | 단조 증가. 순서 뒤바뀜/중복 검출 |
| `snap_id` | 기준으로 삼은 스냅샷. "무엇을 전제로 만들어졌는가" |
| `t_obs_ns` | 사용한 이미지의 촬영 시각 |
| `anchor_mode` | 0 = 관측 시점 pose 기준, 1 = 약속 끝 pose 기준 |
| `policy_id` | 해석 정책 (config json) |
| `dt_ns` | 스텝 간격 |
| `steps[N][6]` | **직전 스텝 기준 증분** dx dy dz [m] + rx ry rz [rad, 회전벡터] |
| `eef[N]` | EEF 동작 신호 0/1 (SO-arm: 그리퍼를 쥐면 3D 펜 토출) |

규칙:
- 위치는 더하고 (`p_k = p_{k-1} + dp_k`), **회전은 곱한다** (`R_k = Exp(w_k) · R_{k-1}`, 월드 기준 왼쪽 곱).
  회전 벡터를 더하면 틀린다.
- `(droll, dpitch, dyaw)` 는 rpy 가 아니라 **회전 벡터**로 해석한다 (축 = 방향, 각 = 길이).
- 증분이라 스텝이 하나라도 빠지면 뒤가 전부 틀어진다. 청크는 **한 메시지로 통째로** 보낸다.
- 단위: m, rad, ns (CLOCK_MONOTONIC).

### 제어 -> AI: StateSnapshot

측정 pose + **약속 궤적**(commit) + 추정 지연(p95, 지터) + 현재 모드.

약속 궤적은 "추론이 끝날 때쯤 로봇이 어디 있을지"를 알려준다.
모델 능력별로 이렇게 쓴다 (**모델 자체는 고치지 않는다**):

| 레벨 | 모델 | 어댑터가 하는 일 | anchor_mode |
|---|---|---|---|
| L0 | 영상 전용 (OpenVLA 계열) | 없음 (t_obs 만 정확히) | OBS_POSE |
| L1 | state 입력형 (ACT/π0/SmolVLA) | 현재 pose 대신 **약속 끝 pose** 를 state 로 | COMMIT_END |
| L2 | prefix 조건화 (RTC 계열) | 약속 궤적 전체를 조건으로 | COMMIT_END |

---

## ★ 전환 보간 알고리즘

예시: x 로 +5 cm 이동 중 **x=3 cm 에서 촬영**, 추론 100 ms 동안 **x=4 cm** 까지 진행,
그때 "(x=3 기준) y 로 +3 cm" 명령이 도착.

목표를 그냥 갈아끼우면 명령이 x 로 -1 cm 점프한다. 대신 오프셋을 따로 둔다.

```
cmd(t) = T(t) ⊕ e(t)

e(0)  = cmd_prev ⊖ T(0)          위치 불연속 제거
ė(0)  = v_cmd_prev - v_T(0)      속도 불연속 제거
ë     = -2ω·ė - ω²·e             임계감쇠 (ω = 1/tau, 정착 ≈ 4.6·tau)
```

결과 (`tools/demo_scenario.py`):

| 방식 | 최종 (x, y) cm | 전환 순간 점프 |
|---|---|---|
| offset_decay (world_fixed) | (3.01, 2.98) | **0.07 mm** |
| hard (블렌딩 없음) | (3.00, 2.98) | 11.10 mm |
| shift | (3.93, 2.38) | 0.06 mm |
| relative (restart_from_now) | (3.93, 2.98) | 0.07 mm |

x 가 4 cm 를 1.5 mm 정도 지나쳤다가 돌아오는데, 이건 제동 거리다.
0.1 m/s 로 달리던 중이라 즉시 설 수 없고, 점프가 없다는 건 곧 제동 거리가 있다는 뜻이다.

### 시간 정렬 방식은 task 가 정한다

- `skip` (world_fixed): 궤적을 절대 시각에 맞추고 지나간 스텝은 건너뛴다.
  용접선처럼 **대상이 월드에 고정된** 작업. "언제 어디 있어야 하는가"가 정해져 있다.
- `restart` (body_relative): 건너뛰지 않고 현재 pose 에서 궤적 전체를 실행한다.
  밀기/흔들기처럼 **모양만 의미가 있는** 동작. 앞을 잘라먹으면 동작이 미완성이 된다.

## AI 가 늦을 때: 안전 대기

```
TRACKING ──(남은 재생 < 0.15 s)──▶ DRAINING   시간축을 늘려 감속 (경로는 그대로)
DRAINING ──(소진)────────────────▶ HOLDING    마지막 명령 pose 유지, 펌프 OFF
HOLDING  ──(2 s 초과)────────────▶ FAULT      수동 재개 필요
```

DRAINING/HOLDING/FAULT 로 들어갈 때마다 `epoch` 을 올린다.
AI 가 "계속 움직인다"고 가정하고 만든 청크는 epoch 이 달라 걸러진다.

---

## 설치 (처음 한 번)

```bash
cd control
./setup_venv.sh          # 가상환경 생성 + 패키지 설치
source .venv/bin/activate
```

활성화하면 프롬프트가 `(control-venv)` 로 바뀐다. 폴더는 `.venv` 지만 표시 이름을
따로 둬서, AI 쪽 환경과 오갈 때 지금 어느 환경인지 헷갈리지 않게 했다.

```
(control-venv) jisu@JISU-5090:~/Documents/pac2026/control$
```

| 파일 | 내용 |
|---|---|
| `requirements.txt` | 실행에 필요한 것 — numpy, pyzmq 뿐 |
| `requirements-dev.txt` | 위 + pytest |
| `setup_venv.sh` | 생성 스크립트. `--force` 로 지우고 다시 만든다 |

- 파이썬은 **시스템 `python3` 로 고정**한다(현재 3.12.3). `PYTHON_BIN=python3.11 ./setup_venv.sh` 처럼 바꿀 수 있다.
- `uv` 가 있으면 `uv` 로, 없으면 `python3 -m venv` 로 만든다.
  Ubuntu 에서 `python3-venv` 패키지가 없으면 `sudo apt install python3.12-venv` 하거나 `uv` 를 설치하면 된다.
- 제어 계층은 torch/lerobot 에 의존하지 않는다. **AI 스택과는 환경도 프로세스도 분리**한다
  (성능 측정에서 그래야 하는 이유가 숫자로 나온다).
- 활성화하지 않고 `./.venv/bin/python …` 로 바로 실행해도 된다. 아래 예시는 그 방식이다.

## 실행

```bash
cd control
./run_tests.sh                                       # 35 tests
./run_tests.sh -k scenario -v                        # 특정 테스트만 자세히
./.venv/bin/python tools/demo_scenario.py            # 전환 보간 비교
./.venv/bin/python tools/run_sim.py                  # 전체 파이프라인 (지연 100±30ms)
./.venv/bin/python tools/run_sim.py --anchor commit  # L1 (약속 끝 기준 계획)
./.venv/bin/python tools/run_sim.py --naive          # 지연 보정 OFF (비교)
./.venv/bin/python tools/run_sim.py --stop-at 3.0    # AI 정지 -> 안전 대기 확인
```

### EE pose 모니터 (실시간, 브라우저)

제어 계층이 내보내는 값을 받아 웹 화면으로 보여준다. 제어에는 관여하지 않는 관찰용 통로다.

```bash
# 터미널 1 — 제어 계층을 실시간으로 (가짜 AI + 가짜 로봇)
./.venv/bin/python tools/run_live.py --hz 500

# 터미널 2 — 모니터 (웹 서버가 함께 뜬다)
./.venv/bin/python tools/ee_monitor.py          # -> http://127.0.0.1:8770
```

화면 구성
- **왼쪽: 제어 계층 구조도.** 각 모듈 박스 안에 그 순간 넘기고 있는 값이 찍힌다
  (수신/폐기 수, 검증 통과·거부 사유, anchor 모드와 건너뛴 스텝, 궤적 위상,
  블렌딩 오프셋과 τ, 재생 배율, 필터 Δ, 리미터 clamp, HAL 로 나가는 목표 pose, 지연 추정).
- **오른쪽: EE pose 그림.** XY 평면도 + XZ 측면도. 확대/축소가 된다
  (휠 = 커서 기준 확대·축소, 드래그 = 이동, 더블클릭 또는 `맞춤` = 자동 추적 복귀,
  키보드 `+` `-` `0`, 터치는 한 손가락 이동·두 손가락 핀치).
  측면도는 가로(x)만 평면도와 함께 움직이고 z 는 자동으로 맞춘다.
  측정 pose(주황), 명령(파랑)과 함께 **AI 명령 청크가 각각 다른 색**으로 찍힌다.
  각 청크는 **추론을 시작한 순간의 기준 위치(anchor)** 에 ◯ 로 표시되고,
  도착했을 때 이미 지나간 스텝은 속 빈 점이다. 그 점들 사이를 명령이 어떻게
  보간해 지나가는지가 그대로 보인다.

데이터 흐름: 제어 루프 → ZeroMQ PUB(JSON) → 모니터 프로세스 → HTTP/SSE → 브라우저.
관찰 채널만 JSON 이다 (제어 경로는 고정 크기 바이너리). `curl localhost:8770/state` 로
그냥 들여다볼 수도 있다.

옵션: `--port`, `--open`(브라우저 자동 실행), `--csv FILE`(기록), `--terminal`(한 줄씩 출력),
`--endpoint tcp://호스트:5557`(다른 PC).

`run_live.py` 옵션: `--stop-ai-at 5` (AI 를 끊어 감속→정지→FAULT 확인),
`--anchor obs|commit`, `--infer-ms/--jitter-ms/--dropout`,
`--ai external` (진짜 AI 노드를 `ipc:///tmp/pac_action` 으로 붙일 때),
`--rt` (SCHED_FIFO 시도).

실로봇 HAL 을 붙여도 모니터는 그대로 쓴다. `ControlLoop(..., monitor_publisher=...)` 만 물려주면 된다.

`run_tests.sh` 안에 `PYTHONPATH=` 와 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 이 들어 있다.
이 PC 의 ROS 2(jazzy) 가 PYTHONPATH 에 있어서, pytest 가 ROS 의 `launch_testing` 플러그인을
자동으로 불러오다가 `yaml` 이 없어 죽기 때문이다. ROS 를 끄는 게 아니라 그 명령에서만 가린다.

### 성능 측정 (미션 요구사항 ⑤)

```bash
./.venv/bin/python tools/bench.py                        # 조건 × AI 부하 기본 조합
./.venv/bin/python tools/bench.py --hz 1000 --secs 10 --out results/
./.venv/bin/python tools/bench.py --rt                   # SCHED_FIFO 시도 (권한 필요)
```

측정 항목은 `control_layer/metrics/` 가 루프 안에서 직접 잰다.

| 요구사항 | 측정 방법 |
|---|---|
| 제어주기와 지터 | 깨어난 시각 간격 − 목표 주기. p50/p95/p99/max + **±100 µs 이내 비율** |
| 틱 연산시간 | 한 틱의 계산 시간. 주기 예산 대비 사용률 |
| AI 추론시간 / 주기 | `t_obs → t_recv` / 연속된 `t_obs` 간격 |
| **End-to-End 지연** | `t_obs → t_apply`. **도착이 아니라 실제로 궤적을 전환한 시점**을 기준으로 잰다 (약속 구간 때문에 기다린 시간도 지연이다) |
| 부하 변화 비교 | `--loads none / thread-py / thread-np / process` |
| 조건별 동작 | `--conditions normal / delayed / lossy / disconnect` + 모드별 체류 시간 |

실측 (이 PC: 커널 6.8.1-realtime, 32코어, governor performance, 1 kHz, 6초, SCHED_FIFO 미적용):

| 조건 | AI 부하 | 지터 p95 | 지터 max | ±100 µs 이내 | 연산 p95 | 추론 p50 | E2E p50 | 정상시간 |
|---|---|---|---|---|---|---|---|---|
| normal | none | 0.1 µs | 2816 µs | **99.9 %** | 193 µs | 100 ms | 126 ms | 98 % |
| delayed | none | 0.1 µs | 516 µs | 95.7 % | 180 µs | 204 ms | 264 ms | 96 % |
| lossy (30% 누락) | none | 0.1 µs | 2828 µs | 99.5 % | 191 µs | 102 ms | 128 ms | 95 % |
| disconnect | none | 0.1 µs | 84 µs | 100 % | 214 µs | 97 ms | 117 ms | 61 % |
| normal | **thread-py** | 25423 µs | 61564 µs | **2.4 %** | 26416 µs | 106 ms | 122 ms | 96 % |
| normal | **process** | 0.1 µs | 5000 µs | **99.4 %** | 286 µs | 100 ms | 127 ms | 98 % |
| normal | thread-np (추가 측정) | 0.0 µs | 793 µs | 99.1 % | 346 µs | 100 ms | 126 ms | 98 % |

아래 세 줄이 미션 필수 고려사항("AI 추론 연산이 실시간 제어 루프의 주기 유지에 영향을
주지 않도록 실행환경을 분리해야 함")에 대한 근거다. 해석에 주의할 점이 있다.

- 무너지는 원인은 **연산량이 아니라 GIL 경합**이다. 같은 numpy 부하(GIL 을 놓는 연산)는
  스레드에서 돌려도 99.1 %, 프로세스로 분리해도 99.3~99.4 % 로 거의 같다(32코어라 CPU 여유가 크다).
  순수 파이썬 코드가 GIL 을 잡은 채 같은 프로세스에서 돌 때만 2 % 대로 떨어진다.
- 실제 AI 추론도 전처리·후처리·어댑터는 파이썬이 GIL 을 잡고 돈다. 그래서 결론은 같다:
  **AI 는 별도 프로세스로 분리한다.** 다만 "부하가 크면 무너진다"가 아니라
  "같은 인터프리터를 공유하면 무너진다"가 정확한 설명이다.
- 코어 격리(isolcpus)나 코어 수가 적은 환경에서는 CPU 경합도 커지므로 다시 측정해야 한다.

`disconnect` 의 정상시간 61 % 는 고장이 아니라 설계대로다. AI 가 끊긴 뒤 나머지 시간은
DRAINING → HOLDING → FAULT 로 안전하게 대기한 시간이다.

### 실측 (시뮬레이션, 용접선 이탈 거리)

| 지연 | 지연 보정 OFF | OBS 기준 (L0) | 약속 끝 기준 (L1) |
|---|---|---|---|
| 100 ± 30 ms | 평균 0.49 mm / 7.7 cm 진행 | 0.28 mm / 10.6 cm | 0.25 mm / 13.4 cm |
| 200 ± 30 ms | 평균 0.71 mm / 9.2 cm 진행 | 0.31 mm / 5.6 cm | **0.25 mm / 11.1 cm** |

지연이 커질수록 L1(약속 끝 기준)의 이점이 뚜렷하다. L0 는 정확도는 유지하지만
건너뛰기와 추격 지연 때문에 진행 속도가 떨어진다.

---

## 튜닝하면서 배운 것 (같은 함정을 다시 밟지 않도록)

1. **1 kHz 명령 경로의 필터 지연을 블렌더 되먹임에 넣지 말 것.**
   필터 시정수(80 ms)가 전환 주기(33 ms)보다 크면, 블렌더가 쌓은 속도가 매번
   지연된 값으로 리셋되어 재생 속도가 1/20 로 죽는다. 재생기는 자기 출력을 기준으로 두고,
   리미터가 포화됐을 때만 현실과 동기화한다.
2. **검증의 스텝 한계와 리미터 속도 한계를 일관되게 맞출 것.**
   스텝 한계가 더 크면 "검증은 통과했는데 리미터가 계속 자르는" 상태가 되고,
   오프셋이 쌓여 진동한다. `max_step_pos_m <= v_max * dt`.
3. **추론은 한 번에 하나만 돌릴 것.**
   추론을 겹쳐 돌리면서 33 ms 마다 궤적을 갈아끼우면, AI 에게 준 약속이 매번 깨진다.
   청크 길이와 추론 주기를 맞추는 편이 맞다.
4. **끝점 외삽 금지.** 궤적이 끝나면 그 자리에 고정한다. 감속은 RateScaler 가 미리 처리한다.

## HAL 계층과의 경계

제어 계층이 로봇에 대해 아는 것은 **월드 좌표계 EEF pose 뿐**이다. 관절도 DOF 도 모른다.
world↔base 변환, IK/FK, 통신 방식 흡수는 HAL 의 몫이다.

```python
hal.capabilities() -> RobotCapabilities      # 기동 시 1회. 속도 한계·작업공간·힘센서 유무
hal.read_state(now_ns) -> RobotState         # 매 틱. 측정 pose + 외력 + ok/note
hal.send_target(now_ns, pose, eef)           # 매 틱. 월드 절대 목표 pose + 0/1
```

- 사양은 **더 보수적인 쪽으로** 반영된다. 로봇이 0.15 m/s 면 config 가 0.3 이어도 0.15 를 쓴다.
- `supports_force=False` 면 Admittance 가 자동으로 꺼진다.
- `ok=False` 가 연속 3회거나 측정 시각이 50 ms 동안 멈추면 FAULT → 정지·펌프 OFF.
  이때도 명령 송신은 계속된다(마지막 값 유지). 복귀는 `loop.resume(now_ns)`.

실제 로봇 HAL 은 1 kHz 루프와 **같은 프로세스 안의 C++** 로 붙는다. `cpp/include/ctl/hal/threaded_hal.hpp` 를
상속해 TODO 3개(연결/읽기/쓰기)를 채운다. Python `hal_client/template_hal.py` 는 같은 규약의 시뮬·검증용이다.

- 안전 분담: 제어 계층 = EE 궤적 품질(감속·정지·펌프 OFF·EE 속도 한계), HAL = 관절 공간 보호.
  HAL 안의 리미터는 선언한 사양보다 넉넉하게 둔다.
- 5축 로봇은 `orientation: "yaw_only"` 로 선언한다. AI 청크의 x·y 축 회전은 수신 단계에서 걷어낸다.

자세한 규약은 **[docs/HAL_INTERFACE.md](docs/HAL_INTERFACE.md)**.

## C++ 빠른 경로 (`cpp/`)

1 kHz 로 도는 부분(재생·블렌딩·필터·리미터·상태기계·HAL 호출)을 C++ 로 옮기는 중이다.
범위와 단계는 **[docs/CPP_FAST_PATH.md](docs/CPP_FAST_PATH.md)**. 지금은 **P1(알고리즘 포팅 + 동등성 검증)** 까지 끝났다.

```bash
./cpp/run_tests.sh              # 골든 생성 -> 빌드 -> 테스트
./cpp/run_tests.sh --no-export  # Python 을 안 바꿨으면 골든 재생성 생략
```

필요한 패키지: `cmake ninja-build g++ libgtest-dev nlohmann-json3-dev` (+ 위의 `.venv`).

- **골든 테스트**: `tools/export_golden.py` 가 Python `ControlLoop` 를 6개 시나리오로 돌리며 틱마다
  입력(측정 상태·채택된 궤적·지터·resume)과 출력(HAL 로 간 pose/eef·모드·epoch·블렌더 상태·클램프 횟수)을
  기록하고, C++ `FastLoop` 에 같은 입력을 넣어 비교한다. 6개 시나리오 20,800 틱 **전부 차이 0**.
- **무할당**: `tick()` 안에서 malloc 0 회 (malloc 을 가로채 센다).
- 틱 계산 시간(참고, RT 설정 없음): C++ p50 0.3 µs / p99.9 0.4 µs. 같은 일을 Python 은 p50 123 µs / p99.9 717 µs.

## 남은 작업

- [ ] 실로봇 HAL (`cpp/include/ctl/hal/threaded_hal.hpp` 를 상속해 SO-101 용 구현, yaw_only IK 포함)
- [ ] Admittance 의 힘 추정 (모터 전류 기반) — 지금은 `enabled=False` 로 통과
- [x] 1 kHz 루프 C++ 포팅 P1 — 알고리즘 + 골든 테스트 (`cpp/`)
- [ ] C++ 포팅 P2 — 공유메모리로 Python 느린 경로와 연결, `run_live --fast cpp`
- [ ] AI 계층 어댑터 (LeRobot 정책의 관절 출력 -> EEF delta 변환)
- [ ] 카메라 타임스탬프 오프셋 캘리브레이션
