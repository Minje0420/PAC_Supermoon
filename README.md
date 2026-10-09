# pac2026-server — 학습·평가·정책 서버 (GPU PC)

시뮬레이션 데이터 생성, BC(ACT)·RL(SAC) 학습, 평가를 하고, 학습한 정책을 **정책 서버**로 띄워
로봇 쪽(`pac2026-client`, Jetson Thor)에 추론을 제공한다.

```
pac2026-server (이 저장소)                                pac2026-client (로봇 PC)
  시뮬 데이터 생성 ─▶ 학습 ─▶ 평가 ─▶ policy_server.py ◀──tcp── ai_node ─▶ 제어 계층 ─▶ HAL ─▶ 시뮬/실물
```

## 설치

```bash
uv sync          # .venv (Python 3.10, lerobot 0.4.4, torch cu128, mujoco ...)
```

`datasets/`, `outputs/` 는 기존 작업 폴더(`../pac2026_dataset/`)로 가는 심볼릭 링크다. 옮기려면 링크를 지우고
실제 폴더를 두면 된다(코드는 `datasets/<repo-id>`, `outputs/<이름>` 상대경로만 쓴다).

## 폴더

| 경로 | 내용 |
|---|---|
| `ai_layer/envs/piper_sim.py` | 실물 Piper 부스를 본뜬 MuJoCo 시뮬 (실물 데이터로 카메라·펜 보정) |
| `ai_layer/tools/generate_piper_demos.py` | Piper 시뮬 시연 자동 생성 (실물 데이터셋과 같은 형식, 병렬) |
| `ai_layer/tools/generate_demos.py`, `scripted_expert.py` | 기존 팔 없는 SO-101 리그 시연 생성 |
| `ai_layer/train_bc.py` | ACT 학습 — 여러 데이터셋 섞기(`--weights`), 고정캠 드롭아웃, `--init-from`, 평가용 에피소드 빼기(`--holdout-every`) |
| `ai_layer/train_rl.py` | SAC — `--env piper`(Piper 시뮬, 손목 이미지 + seam 특징) / `--env so101` |
| `ai_layer/tools/eval_bc_offline.py` | 학습에서 뺀 실물 시연으로 1초 경로 오차 [mm] |
| `ai_layer/tools/eval_piper_sim.py` | Piper 시뮬에서 직접 그려 보고 채점 (+영상) |
| `ai_layer/control_bridge/policy_server.py` | 정책 서버 (ZeroMQ REQ/REP, 기본 tcp 5560) |
| `ai_layer/gui/`, `tools/record_*.py` | 조이스틱/GUI 시연 녹화 (SO-101 시뮬, 실물) |
| `assets/` | `piper/`(MuJoCo Menagerie, MIT), `so101/`(장면·선 텍스처), `pac_supermoon/` |
| `COMMANDS.md` | 명령어 모음 · `ai_layer/TRAINING_GUIDE.md` 단계별 설명 |

## 흐름 (Piper)

```bash
export PYTHONPATH=.
# 1) 시뮬 데이터 (1000개 ≈ 15분)
uv run python ai_layer/tools/generate_piper_demos.py --repo-id piper-sim-1000 --num-episodes 1000 --workers 16
# 2) 시뮬 사전학습 -> 실물 파인튜닝
uv run python ai_layer/train_bc.py --repo-id piper-sim-1000 --epochs 5 --batch-size 64 --num-workers 16 --out-dir outputs/bc_psim
uv run python ai_layer/train_bc.py --repo-id ddyyuu/piper-user-20261008-flange-2cam-v1 piper-sim-1000 --weights 2 1 \
    --init-from outputs/bc_psim/last --epochs 3 --batch-size 64 --num-workers 16 --out-dir outputs/bc_piper_psim_all130
#    (비교 실험이면 --holdout-every 10 0 --holdout-offset 4 로 실물 13개를 빼고 eval_bc_offline.py 로 평가)
# 3) 평가
uv run python ai_layer/tools/eval_piper_sim.py --checkpoint outputs/bc_piper_psim_all130/last --episodes-per-scene 2
# 4) 배포
uv run python ai_layer/control_bridge/policy_server.py --checkpoint outputs/bc_piper_psim_all130/last
```

## 2026-10-09 기준 결과 요약

| 모델 | 실물 시연 13개(학습 제외) 1초 위치 오차 | Piper 시뮬 경로 진행 |
|---|---|---|
| Piper 시뮬 사전학습 + 실물 117 (`bc_piper_psim`) | 14.8 mm | 99.9% |
| 기존 SO-101 시뮬 사전학습 + 실물 117 (고정캠/손목캠) | 15.2 / 15.3 mm | 22% / 45% |
| 기준: 직전 움직임 반복 | 27.5 mm | — |

## 알아둘 것

- **서버 Piper 시뮬의 로봇 모델**은 MuJoCo Menagerie MJCF 다. PAC_hal README 에 따르면 이 MJCF 는 joint2 마운트
  피치가 공식 URDF 와 2° 다르고, 그래서 플랜지 위치를 `FLANGE_IN_LINK6` 로 보정했다(실물 대비 평균 2.9mm).
  클라이언트 시뮬은 HAL 정본 URDF 를 쓴다(실물 SDK 플랜지와 0.09mm). 서버 시뮬도 같은 URDF 로 바꾸면 더 정확해진다.
- **펜 끝 위치·로봇 베이스 높이**는 실물 영상에서 역산한 추정값이다 (`envs/piper_sim.py` 맨 위). 실측해서 고칠 것.
- **실물 트리거 라벨**(action 7번째)은 켜짐 비율이 4%뿐이라 실제 분사와 맞는지 확인이 필요하다.
- 로봇 쪽 좌표 규약·그리기 자세 차이(15.5°)는 `pac2026-client/README.md` 참고.
