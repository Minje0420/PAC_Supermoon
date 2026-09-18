# HAL 인터페이스 규약

제어 계층 ↔ 통신 HAL 계층의 경계 문서. HAL 을 구현하는 사람이 이 문서만 보고 시작할 수 있게 쓴다.

코드 기준: `control_layer/hal_client/base.py`
시작점: `control_layer/hal_client/template_hal.py` 를 복사해서 TODO 3개를 채운다.
동작 예시: `control_layer/hal_client/sim_hal.py` (가짜 로봇, 전부 구현되어 있음)

---

## 1. 한눈에

구현할 것은 세 개뿐이다.

```python
class MyRobotHal(HalClient):
    def capabilities(self) -> RobotCapabilities: ...   # 기동 시 1회
    def read_state(self, now_ns: int) -> RobotState: ...  # 매 틱 (1 kHz)
    def send_target(self, now_ns: int, pose: Pose, eef: int) -> None: ...  # 매 틱
```

```
        제어 계층                                     HAL 계층 (당신)            로봇
           │                                              │                      │
           │── send_target(t, pose, eef) ────────────────▶│ world→base, IK ─────▶│
           │      월드 EEF 절대 pose + 0/1                 │                      │
           │                                              │                      │
           │◀── read_state(t) → RobotState ───────────────│◀── FK, base→world ───│
           │      측정 pose + wrench + ok                  │                      │
```

**제어 계층은 로봇의 관절도 DOF 도 모른다.** 월드 좌표계 EEF pose 만 안다.
world↔base 변환, IK/FK, EtherCAT·ROS 2 등 통신 방식 흡수는 전부 HAL 의 몫이다.

## 2. 공통 규약

| 항목 | 규약 |
|---|---|
| 좌표계 | **월드(world)**. `base_frame` 이 world 가 아니면 HAL 이 변환한다 |
| 위치 | `float64[3]` = x, y, z **[m]** |
| 자세 | `float64[4]` 쿼터니언 **(x, y, z, w) 순서**, 정규화됨 |
| 시각 | `int64` ns, **`CLOCK_MONOTONIC`** (`time.monotonic_ns()`) |
| EEF 신호 | `int` 0 또는 1 (펌프/그리퍼) |
| 호출 주기 | 1 kHz (기본). `send_target`, `read_state` 각각 매 틱 1회 |

> 쿼터니언 순서에 주의. scipy 의 `Rotation.as_quat()` 과 같은 (x,y,z,w) 이다.
> ROS 메시지도 같은 순서지만, 일부 라이브러리는 (w,x,y,z) 를 쓴다.

## 3. 제어 계층 → HAL : `send_target(now_ns, pose, eef)`

| 값 | 형식 | 의미 |
|---|---|---|
| `now_ns` | int64 | 송신 시각 |
| `pose.p` | float64[3] | 월드 좌표계 EEF 목표 위치 [m] |
| `pose.q` | float64[4] | EEF 목표 자세 (x,y,z,w) |
| `eef` | 0/1 | 펌프·그리퍼 동작 신호 |

### 믿어도 되는 것 (제어 계층이 보장한다)

- **절대 목표 pose 다. delta 가 아니다.** (delta 는 AI→제어 구간의 규약이고, 제어 계층에서 절대값으로 바뀐다)
- **매 틱 빠짐없이 들어온다.** AI 가 끊겨도 멈추지 않고 마지막 유지값을 계속 보낸다. 명령이 안 오는 상황은 없다.
- **연속이다.** 위치·속도가 이어지고(C1), `capabilities()` 로 선언한 속도·가속도 한계 안이다.
- **검증을 통과했다.** NaN 없음, 작업공간 안, 스텝 한계 안.
- **누적 상태가 없다.** 한 틱 놓쳐도 다음 값만 쓰면 된다. 재동기화가 필요 없다.

### HAL 이 할 일

1. world → robot base 좌표 변환
2. IK (로봇이 pose 명령을 직접 받으면 생략)
3. 관절/직교 명령 전송, `eef` 를 IO 로 출력
4. **IK 해가 없거나 특이점이면 조용히 무시하지 말 것.** `ok=False` + `note` 로 알린다.
   제어 계층이 FAULT 로 안전하게 멈춘다.

## 4. HAL → 제어 계층 : `read_state(now_ns) -> RobotState`

| 필드 | 형식 | 의미 |
|---|---|---|
| `t_ns` | int64 | **측정 시각** (명령을 보낸 시각이 아니다) |
| `pose` | Pose | FK 를 거쳐 월드 좌표계로 변환한 실제 EEF pose |
| `wrench` | float64[6] | 추정 외력 `[fx, fy, fz, tx, ty, tz]`, 월드 기준. 없으면 0 |
| `ok` | bool | False 면 제어 계층이 FAULT 로 간다 |
| `note` | str | 이상 사유 (로그·모니터에 표시) |

### `t_ns` 가 왜 중요한가

제어 계층은 이 시각으로 **pose 이력**을 만든다. AI 가 "이 이미지를 t_obs 에 봤다"고 알려주면,
그 시각의 pose 를 이력에서 되찾아 AI 명령의 기준점(anchor)으로 쓴다.
`t_ns` 가 부정확하면 **지연 보정 전체가 틀어진다.**

- 드라이버가 타임스탬프를 주면 그 값을 쓴다 (권장).
- 없으면 실제로 읽은 순간의 `time.monotonic_ns()` 를 쓴다.
- 명령을 보낸 시각이나 고정값을 넣지 않는다. 값이 갱신되지 않으면 제어 계층이 통신 이상으로 판정한다.

## 5. `capabilities()` — 로봇 사양

기동할 때 한 번 호출된다. 제어 계층은 이 값과 자기 설정 중 **항상 더 보수적인 쪽**을 택한다.
덕분에 로봇을 바꿔 끼워도 제어 계층 설정을 고칠 필요가 없다.

| 필드 | 기본 | 제어 계층에 미치는 영향 |
|---|---|---|
| `name`, `dof`, `urdf` | — | 표시·기록용 |
| `control_mode` | `"pose"` | `pose` 외에는 경고를 남긴다 (현재 pose 만 지원) |
| `supports_force` | `False` | False 면 **Admittance 보정이 자동으로 꺼진다** |
| `v_max`, `a_max`, `w_max`, `alpha_max` | 0.3 / 3.0 / 2.0 / 20.0 | 리미터와 **청크 검증 한계**가 이 값으로 조여진다 |
| `workspace_min/max` | ±1 m | 정책의 작업공간과 **교집합**. 벗어나는 궤적은 받기 전에 거부 |
| `control_period_ns` | 1 ms | 제어 주기보다 크면 경고를 남긴다 |
| `base_frame` | `"world"` | world 가 아니면 HAL 이 변환해야 한다는 표시 |
| `eef_type` | `"binary"` | 0/1 신호 |

사양은 코드가 아니라 **json 파일**로 두길 권한다 (`config/robot/example_so101.json` 참고).

```python
class MyRobotHal(HalClient):
    def __init__(self, caps_json="config/robot/so101_leader.json"):
        self._caps = RobotCapabilities.from_json(caps_json)
    def capabilities(self):
        return self._caps
```

```json
{
  "name": "so101-leader", "dof": 6,
  "control_mode": "pose", "supports_force": false,
  "v_max": 0.15, "a_max": 1.5, "w_max": 1.5, "alpha_max": 10.0,
  "workspace_min": [-0.30, -0.30, 0.0],
  "workspace_max": [ 0.30,  0.30, 0.35],
  "control_period_ns": 2000000,
  "base_frame": "world", "eef_type": "binary",
  "urdf": "so101/so101.urdf"
}
```

모르는 키는 `extra` 에 담기므로 로봇별 항목을 자유롭게 더 넣어도 된다.

## 6. 이상 처리

| 상황 | HAL 이 할 일 | 제어 계층의 반응 |
|---|---|---|
| 통신 단절, 서보 에러, IK 실패 | `ok=False`, `note="사유"` | **연속 3회**면 FAULT → 정지, 펌프 OFF |
| HAL 이 상태를 갱신 못 함 | (아무것도 못 함) | `t_ns` 가 **50 ms** 동안 그대로면 FAULT |
| 일시적 한 틱 오류 | `ok=False` 1~2회 | 무시 (한두 번 튀는 걸로 멈추지 않는다) |

FAULT 에서도 **명령 송신은 계속된다.** 마지막 pose 를 유지한 채 `eef=0` 으로 내보낸다.
급정지하거나 명령을 끊지 않는다.

복귀는 사람이 확인한 뒤 `loop.resume(now_ns)` 로 한다. HAL 이 `ok=True` 여야 복귀되고,
복귀 지점은 **현재 측정 pose** 라 명령이 점프하지 않는다.

임계값은 `LoopConfig` 에서 조정한다: `hal_fault_after`, `hal_stale_after_ms`, `apply_capabilities`.

## 7. 구현 체크리스트

- [ ] `read_state` / `send_target` 이 **블로킹하지 않는다** — 1 kHz 루프 안에서 직접 호출된다.
      I/O 는 별도 스레드에서 하고, 이 둘은 최신값 슬롯을 읽고 쓰기만 한다. (`template_hal.py` 의 뼈대가 그 구조다)
- [ ] `read_state` 안에서 메모리 할당·로그 파일 쓰기·락 대기를 하지 않는다.
- [ ] `t_ns` 가 실제 측정 시각이고 매번 갱신된다.
- [ ] pose 가 월드 좌표계이고 쿼터니언이 (x,y,z,w) 정규화 상태다.
- [ ] `capabilities()` 의 속도·작업공간이 **실제 로봇보다 크지 않다** (제어 계층이 그대로 믿는다).
- [ ] 예외를 삼키지 않고 `ok=False` + `note` 로 올린다.
- [ ] `close()` 에서 스레드와 자원을 정리한다.

## 8. 붙여보기

```python
from control_layer.loop.rt_loop import ControlLoop, LoopConfig

hal = MyRobotHal("config/robot/so101_leader.json")
hal.start()                     # I/O 스레드 기동
loop = ControlLoop(hal, ingest, policies, LoopConfig(period_ns=1_000_000))
```

`tools/run_live.py` 의 `SimHal` 자리를 새 HAL 로 바꾸면 그대로 돌아간다.
`tools/ee_monitor.py` 로 무엇이 나가고 들어오는지 실시간으로 확인할 수 있다.

테스트는 `tests/test_hal_interface.py` 를 참고한다. `FakeHal` 처럼 상태를 조작하는
가짜 HAL 을 만들면 실로봇 없이 이상 처리까지 검증할 수 있다.

## 9. 아직 정해지지 않은 것

- **프로세스 분리 시의 전송 규약.** 지금 `HalClient` 는 in-process 파이썬 인터페이스다.
  HAL 을 ROS 2 노드나 별도 프로세스로 만든다면 위 필드(t_ns, p[3], q[4], eef)를 실을
  메시지를 정해야 한다. AI 쪽처럼 고정 크기 바이너리로 간다면
  `protocol/chunk_codec.py` 와 같은 방식을 그대로 쓰면 된다.
- **관절 공간 명령.** 현재 `control_mode` 는 `pose` 만 지원한다. 관절 직접 제어가 필요하면
  제어 계층에 관절 경로를 추가해야 한다 (지금은 EEF pose 만 다룬다).
- **다중 로봇.** HAL 인스턴스 1개 = 로봇 1대 기준이다.
