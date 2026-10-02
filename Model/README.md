# SO-101 + NEW GRIPPER

[기존 모델 브랜치](https://github.com/Minje0420/PAC_Supermoon/tree/codex/add-so101-final-effector)를 기준으로 jaw만 교체했습니다. 몸통·405 홀더·프레임·랙·기어와 모든 관절 설정은 유지했습니다.

- [완성 URDF](urdf/so_arm_with_gopro_final.urdf)
- [열림·중간·닫힘](verification/open_half_closed.png)
- [검증 결과](verification/result.json)
- [원본 CAD 내보내기](source/NEW%20GRIPPER.zip)

이 폴더 전체를 복사하면 됩니다. 필요한 메시 31개는 `urdf/assets`와 `urdf/meshes`에 있으며 경로는 모두 상대 경로입니다.

`gripper`: 열림 `0 rad` → 닫힘 `5.235988 rad`.
두 slider는 `mimic`으로 `-0.0072 × gripper`에 연동됩니다. 독립적으로 제어하지 마세요.

NumPy가 설치된 Python에서 `python tools/verify_model.py`로 검증할 수 있습니다. 실물 구동·접촉 시뮬레이션은 수행하지 않았습니다.
