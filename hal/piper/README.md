# AgileX Piper 모델

HAL 이 쓰는 Piper 파일. 저장소만 받으면 (Jetson Thor 등) `/SHARED` 없이 다시 생성·확인할 수 있게 복사해 둔 것이다.

| 파일 | 내용 |
|---|---|
| `piper.urdf`, `meshes/*.STL`, `LICENSE` | `/SHARED/robots/piper/urdf/` 를 그대로 복사 (2026-10-08). 원본은 [agilexrobotics/piper_ros](https://github.com/agilexrobotics/piper_ros) `noetic` 브랜치 `piper_description.urdf`, MIT |
| `piper_kinematic.urdf` | 위 URDF 에서 모양을 빼고 펜촉 `tcp_link` 를 붙인 계산용 (`tools/piper_pen_tcp.py` 가 만든다) |

- 기구학·관성 모두 이 URDF 가 정본이다. `/SHARED/robots/piper/mjcf/piper.xml` 은 구버전이라 joint2 마운트 피치가 2 도 다르다 (가져오지 않음).
- 루트 링크는 `dummy_link` (`base_link` 는 그 자식). 메시 경로는 `meshes/...` 상대경로라 이 폴더 구조를 유지한다.
- C++ HAL 은 실행 중에 이 파일들을 읽지 않는다. 사슬 상수는 `cpp/piper_model.hpp` 에 박혀 있다.
  펜 장착이나 URDF 가 바뀔 때만 `tools/piper_pen_tcp.py` 로 다시 만든다.
