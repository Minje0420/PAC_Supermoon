# PAC_Supermoon

PAC 자료 공유 저장소입니다.

## SO-101 최종 이펙터 URDF

기존 SO-101 몸통에 2026-09-18 최종 405 카메라 홀더를 결합한 모델입니다.
기존 관절·좌표축·오프셋·TCP와 양쪽 집게의 개폐 연동 설정을 유지했습니다.

- [전체 로봇 URDF](final_effector/urdf/so_arm_with_gopro_final.urdf)
- [모델과 모든 메시](final_effector)
- [열림·중간·닫힘 미리보기](final_effector/verification/open_half_closed.png)
- [검증 결과](final_effector/verification/result.json)

저장소를 내려받은 뒤 `final_effector/urdf/so_arm_with_gopro_final.urdf`를
URDF 뷰어 또는 로더로 열면 됩니다. `final_effector` 폴더만 별도로 전달해도
사용할 수 있습니다. 메시 32개를 모두 포함하며 경로가 상대 경로이므로
내부 폴더 구조를 유지해야 합니다.

![SO-101 전체 결합 모델](final_effector/verification/assembled_robot.png)

미리보기에서만 홀더는 주황색, 손가락은 청록색입니다.
URDF의 실제 재질은 기존 검정색 그대로입니다.

### 개폐 설정

| 항목 | 값 |
| --- | --- |
| 구동 관절 | `gripper` |
| 열린 기준 | `0 rad` |
| 기존 닫힘 한계 | `5.235987755982989 rad` (300도) |
| 양쪽 랙 연동 | `slider_1 = slider_2 = -0.0072 * gripper` |
| 각 랙 이동 범위 | `-0.03769911184307752 … 0 m` |
| root → TCP | `xyz="0 0 -0.14"`, `rpy="0 0 0"` |

`mimic`을 지원하는 로더에서는 `gripper` 제어 시 두 slider가 연동됩니다.
자동 적용하지 않는 제어기는 위 식으로 두 slider 값도 갱신해야 합니다.
위 값은 URDF 모델 좌표이며 실물 엔코더 값이 아닙니다.

### 검증

NumPy가 설치된 Python 3.9 이상에서 다음 명령으로 검증할 수 있습니다.

```bash
python3 final_effector/verify_model.py
```

Matplotlib도 설치되어 있으면 `--preview` 옵션으로 미리보기를 재생성할 수 있습니다.

29개 링크·28개 관절과 모든 메시 참조를 검사하고, 닫기·열기 각각 101개
위치에서 이전 모델과 동일한 링크 자세와 개폐 연동을 확인합니다.
`verification/manifest.json`에는 파일 SHA-256과 새 홀더의 좌표 변환을 기록했습니다.

검증은 파일·장착 위치·URDF 운동학 기준입니다. 실물 구동이나 접촉·충돌
시뮬레이션은 수행하지 않았고, 기존 질량·관성·충돌 설정을 유지했습니다.
