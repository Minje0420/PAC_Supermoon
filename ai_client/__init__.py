"""로봇 쪽 AI 노드: 카메라 + 제어 계층 스냅샷 -> 정책 서버(pac2026-server) 원격 추론 -> ActionChunk.

- ai_node.py          실행 노드 (스냅샷 SUB -> 이미지 -> 원격 추론 -> 청크 PUB)
- chunk_builder.py    모델 청크 (T,7) -> ActionChunk (한계 클립, eef 매핑)
- snapshot_adapter.py StateSnapshot -> 모델 state(9D), anchor 선택
- frame_adapter.py    제어 계층 펜촉 TCP <-> 모델 학습 규약(Piper 플랜지) 변환
- protocol.py         제어 계층 규약 (control/control_layer/protocol 재사용)
"""
