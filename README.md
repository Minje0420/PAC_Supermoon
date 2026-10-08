# PAC_Supermoon

PAC 자료 공유 저장소입니다.

## SO-101 URDF 모델

SO-101의 jaw만 교체했습니다. 몸통·홀더·관절축·오프셋·개폐 범위는 유지했습니다.

- [전체 로봇 URDF](Model/urdf/so_arm_with_gopro_final.urdf)
- [모델과 필요한 모든 파일](Model)
- [열림·중간·닫힘 미리보기](Model/verification/open_half_closed.png)

`Model` 폴더 전체를 내려받으세요. 메시 31개를 포함하며 내부 상대 경로를 유지해야 합니다.

`gripper` 하나로 양쪽 jaw가 연동됩니다: 열림 `0 rad`, 닫힘 `5.235988 rad`. 두 slider는 `-0.0072 × gripper`를 따릅니다. URDF `mimic` 지원이 필요합니다.

![SO-101 전체 모델](Model/verification/assembled_robot.png)

개폐 각각 101개 자세와 메시 경로를 검증했습니다. 실물 구동·접촉 시뮬레이션은 미실시입니다.

## 텔레옵 데이터 수집

[teleop/](teleop/)에 현재 deploy 설정·실물 리더/팔로워 calibration·보정된 TCP/URDF와
모든 메시·중력보상·RGB 선택 수집·LeRobot 변환 코드를 묶었습니다.
같은 로봇용이며, 다른 컴퓨터에서는 [설치·실행 안내](teleop/README.md)를 따르세요.
실행 모델은 `teleop/ik/urdf/`의 TCP 보정본입니다. 수집 데이터·가상환경·추론 서버 설정은 제외했습니다.
