#!/usr/bin/env bash
# PAC2026 제어 계층 — 가상환경 생성 스크립트
#
#   ./setup_venv.sh            없으면 만들고, 있으면 패키지만 맞춰준다
#   ./setup_venv.sh --force    지우고 새로 만든다
#
# 활성화하면 프롬프트에 (control-venv) 로 뜬다. 폴더 이름(.venv)과 표시 이름을
# 분리해 두는 편이, 여러 venv 를 오갈 때 지금 어느 환경인지 헷갈리지 않는다.
#
# uv 가 있으면 uv 로 만든다 (Ubuntu 에서 python3-venv 패키지가 없어도 동작).
# 없으면 표준 python3 -m venv 로 떨어진다.
set -euo pipefail
cd "$(dirname "$0")"

VENV_DIR="${VENV_DIR:-.venv}"
PROMPT_NAME="control-venv"
# 시스템 파이썬으로 고정한다. uv 는 놔두면 자기가 받아둔 다른 버전을 고를 수 있는데,
# 버전이 조용히 바뀌면 나중에 재현이 안 된다.
PYTHON_BIN="${PYTHON_BIN:-python3}"
FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

have_uv() { command -v uv >/dev/null 2>&1; }

if [[ -d "$VENV_DIR" && $FORCE -eq 1 ]]; then
  echo "[setup] 기존 $VENV_DIR 삭제"
  rm -rf "$VENV_DIR"
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[setup] 가상환경 생성: $VENV_DIR  (표시 이름: $PROMPT_NAME)"
  if have_uv; then
    uv venv --python "$(command -v "$PYTHON_BIN")" --prompt "$PROMPT_NAME" "$VENV_DIR"
  elif "$PYTHON_BIN" -m venv --prompt "$PROMPT_NAME" "$VENV_DIR" 2>/dev/null; then
    "$VENV_DIR/bin/python" -m pip install -q --upgrade pip
  else
    cat >&2 <<'MSG'
[setup] 실패: python3 -m venv 를 쓸 수 없습니다 (ensurepip 없음).
        둘 중 하나로 해결하세요.
          sudo apt install python3.12-venv
          또는 uv 설치:  curl -LsSf https://astral.sh/uv/install.sh | sh
MSG
    exit 1
  fi
else
  echo "[setup] 기존 $VENV_DIR 사용 (새로 만들려면 --force)"
fi

echo "[setup] 패키지 설치"
if have_uv; then
  uv pip install --quiet --python "$VENV_DIR/bin/python" -r requirements-dev.txt
else
  "$VENV_DIR/bin/python" -m pip install -q -r requirements-dev.txt
fi

"$VENV_DIR/bin/python" - <<'PY'
import numpy, zmq, pytest, sys
print(f"[setup] python {sys.version.split()[0]} · numpy {numpy.__version__} · "
      f"pyzmq {zmq.__version__} · pytest {pytest.__version__}")
PY

cat <<MSG

[setup] 완료.
  활성화 :  source $VENV_DIR/bin/activate      -> 프롬프트에 ($PROMPT_NAME) 표시
  해제   :  deactivate
  테스트 :  ./run_tests.sh
MSG
