"""서버 쪽 배포 코드.

- policy_server.py   학습한 체크포인트를 띄워 두고 클라이언트(pac2026-client ai_client/ai_node.py)의 추론 요청에 답한다
- protocol.py        제어 규약 복사본 (check_dataset.py가 청크 한계 검사에 씀)
- chunk_builder.py   모델 청크 (T,7) -> ActionChunk 한계 (check_dataset.py가 씀)

로봇 쪽(카메라, 스냅샷, 청크 송신, 제어 계층, HAL)은 pac2026-client 저장소에 있다.
"""
