# 같은 PAC SO-101 — 텔레옵 데이터 수집 인수인계

현재 deploy 제어값과 보정된 좌표계를 보존한 **독립 실행 폴더**다.
`teleop/` 전체를 복사하면 된다. 재캘리브레이션·원점/EEPROM 수정은 하지 않는다.
모델 추론 서버·학습 체크포인트·기존 수집 데이터·가상환경은 필요 없어 포함하지 않았다.

## 고정한 세팅

| 항목 | 값 |
|---|---|
| Follower / Leader USB serial | `5ABA005196` / `5AB0179638` |
| 팔 PID / K_ext / 외부 보정 cap | `64/0/32` / `0.5` / `±2°` |
| 중력보정 배율 / 이펙터 합산 질량 | `1.0` / `223.246g` |
| 질량 구성 | 기존 고정부 87g + jaw 50g + D405 60g + 홀더 26.246g |
| 그리퍼 raw / 데이터 좌표 | 열림 `1000`, 닫힘 `4000` / 열림 `.441305`, 닫힘 `0` |
| TCP | 새 jaw 접촉면 중앙에서 손목 쪽으로 20mm 이동 |
| 손목 정렬 | 기존 동작 대비 모터 영점 -90° 보정 유지 |
| 리더 그리퍼 calibration | `2027..2556`, span `529` |

P=1..64 탐색 설정은 별도의 튜닝 작업이며 **임시 best를 적용하지 않았다**.
이 폴더의 `ik/urdf/so_arm_with_gopro_final.urdf`가 실행 기준이며 메시 31개가 모두 포함된다.
저장소 루트 `Model/`은 이전 기구 전달본이다. 실행에는 여기의 TCP 수정본을 사용한다.
카메라 장착 CoM은 추정값이다. 광학 중심 기준 hand-eye extrinsics는 검증되지 않았다.

## 다른 PC에서 설치

Python **3.12 이상**, Linux 터미널, 해당 USB/카메라 접근 권한이 필요하다.
`.venv`를 다른 컴퓨터에서 가져오지 않는다. 아래는 `teleop/`에서 실행한다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# D405를 사용하면 추가 설치
python -m pip install -r requirements-realsense.txt
python validate_bundle.py
python -m pytest tests -q
python collect.py ports
```

공식 LeRobot **0.6.2, commit 5aa74557f84c54d4b458f8b9643c5aa2982acfed**의
소스·설치 메타데이터·Apache-2.0 라이선스를 `vendor/lerobot/`에 포함했다.
설치 시 의존성 다운로드용 인터넷은 필요하다. LeRobot 소스를 임의로 업데이트하지 않는다.

## 텔레옵 / 기록

다른 제어기를 종료하고 팔을 지지하며 전체 이동 경로를 비운다.
즉시 전원을 차단할 수 있게 준비한다. `--yes`는 최초 Enter만 생략한다.

```bash
# 관절/TCP만 기록. RGB 없는 데이터는 영상 기반 VLA 학습용이 아니다.
python collect.py record --task "pick and place the target object" \
  --confirm-live-io --environment-cleared --yes

# D405 RGB: 실제 카메라 serial을 넣는다(로봇 USB serial과 별개).
python collect.py record --camera realsense --camera-serial CAMERA_SERIAL \
  --task "pick and place the target object" \
  --confirm-live-io --environment-cleared --yes

# USB/GoPro 입력: 실제 V4L2 장치/카메라 index를 넣는다.
python collect.py record --camera opencv --camera-device /dev/video2 \
  --task "pick and place the target object" \
  --confirm-live-io --environment-cleared --yes

# 기록 없이 제어만 확인
python collect.py teleop --confirm-live-io --environment-cleared --yes
```

`CAMERA_SERIAL`, `/dev/video2`는 예시다. 카메라 해상도 기본 640×480이며
`--width`/`--height`로 지정한다. 해당 카메라가 지원하는 스트림이어야 한다.
포트는 serial로 찾으므로 `/dev/ttyACM0/1`이 바뀌어도 된다. 필요 시
`--port`/`--leader-port`를 지정하면 해당 serial과 일치할 때만 허용한다.
리더 열림/닫힘이 반대로 보이면 `--invert-leader-gripper`를 사용한다.
순정 `lerobot-record`/`lerobot-teleoperate`의 follower 경로로 직접 구동하지 않는다.
그 경로는 여기의 raw 개폐 방향·그리퍼 보호·배포 중력보정을 적용하지 않는다.

시작 순서는 **읽기 검증 → 필요 시 EEPROM 안쪽 복귀 → 저장된 deploy 시작 자세 →
리더 자세 정렬 → Enter → 텔레옵**이다. 팔의 시작 정렬은 URDF 각도/초기 위치의
64 raw 차단 없이 실행하며, 원래 팔 속도·가속도 레지스터는 바꾸지 않는다.
3초는 궤적 시간일 뿐이며 실제 도착까지 토크를 유지한다.
EEPROM 안쪽 목표·그리퍼 1000..4000·통신/정체/역방향/OFF 검사는 유지한다.
리더 정렬 중에도 팔을 받치고, q/Ctrl+C 이후에는 팔이 처질 수 있으므로 지지한다.

| 키 | 동작 |
|---|---|
| `r` | 새 에피소드 기록 시작 |
| `s` | 현재 에피소드 저장, 텔레옵은 계속 |
| `d` | 폐기 표시, 원본 파일은 보존 |
| `q` | 현재 에피소드 저장 후 토크 OFF 종료 |
| Ctrl+C / 오류 | 토크 OFF 시도, 현재 에피소드는 INTERRUPTED로 보존 |

`--episode-seconds 60`이면 한 에피소드를 60초 후 저장하며 환경 리셋 후
`r`로 다음 기록을 시작한다. `--episodes 20`은 저장된 20개 후 종료한다.
루프는 30Hz를 요청하지만 USB 지연에 따라 실제 주기는 달라진다.
원본 실시간 timestamp를 보존하며 내보낼 때 기본 10Hz로 재샘플링한다.
그리퍼는 기존 텔레옵의 토크 제한 500·속도 50·가속도 5·최대 200 raw 갱신을 유지한다.
다른 실물 로봇에 이 calibration을 그대로 적용하지 않는다.

## 저장되는 것 / 학습 데이터 변환

```text
data/capture_<시간>/
  session.json             세팅·calibration/URDF 해시·카메라 선택
  startup.csv              시작 정렬 측정
  run_status.json          종료/토크 OFF 확인 결과
  episode_000000/
    episode.json           COMPLETE / INTERRUPTED / DISCARDED
    samples.jsonl          리더 입력, raw, 현재/목표/전송 관절, EE, 중력/외부 보정
    rgb/000000.jpg          RGB 사용 시 대응 영상(JPEG quality 95)
```

관절과 RGB는 같은 샘플 번호로 연결한다. 호스트 카메라 timestamp/영상 age도
기록하지만 하드웨어 동기화나 외부 TCP 위치 실측을 했다는 뜻은 아니다.
실물 FK 기반 위치이며 늘어짐·기구 오차는 관측되지 않을 수 있다.
저장/영상 인코딩은 제어와 분리하며 큐가 가득 차면 샘플을 누락하지 않고 중단한다.
완료 상태가 없는/중단/폐기 에피소드는 기본 변환에서 제외한다.

```bash
# 기존 deploy용 6차원, yaw-free TCP 표현
python export_lerobot.py --source data/capture_실제폴더 \
  --out datasets/pac_ee --space ee --fps 10

# 공식 SO-101 관절 표현이 필요한 별도 학습용
python export_lerobot.py --source data/capture_실제폴더 \
  --out datasets/pac_joint --space joint --fps 10
```

`ee`는 `[x,y,z,roll,pitch,gripper]`, 단위 `m,m,m,rad,rad,dataset_gripper`다.
회전은 intrinsic Euler ZYX의 `[roll,pitch]`, yaw는 action 차원이 아니다.
`joint`는 팔 5축 **캘리브레이션 모터 각도(deg)** + 그리퍼 **열림 %(0..100)** 이다.
두 표현을 섞지 않는다. `pac_schema.json`에 단위와 좌표 계약을 저장한다.

기본 `action`은 **리더의 nominal 목표**, `observation.state`는 측정된 follower다.
이미 보정된 전송 목표를 학습하면 배포에서 중력보정을 다시 더할 수 있으므로
전송값은 원본에 별도로 남긴다. 필요 시에만 `--action-source sent`를 사용한다.
균일 시간축은 직전 실제 샘플로 생성하고 0.5초 초과 공백을 숨기지 않는다.
로컬 LeRobot 데이터셋을 만들며 Hugging Face 업로드는 수행하지 않는다.
카메라/TCP가 바뀌었으므로 기존 정책을 그대로 써도 된다는 보장은 아니다.

`validate_bundle.py`와 모의 테스트는 하드웨어/네트워크 접근 없이 실행한다.
**이 패키지로 실물 텔레옵·RGB 수집은 아직 실행하지 않았다.**
