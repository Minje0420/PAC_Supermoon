"""C++ FK 검증용 기준값 생성 (placo FK = 정답).

    python tests/gen_golden_fk.py          -> cpp/golden_fk.txt
한 줄 = 관절 5개 + TCP 변환행렬 3x4 (행 우선) 12개.
"""
import sys
from pathlib import Path
import numpy as np

HAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HAL / "so_arm"))
from yaw_only_ik import YawOnlyIK  # noqa: E402

ik = YawOnlyIK(HAL / "so_arm" / "so_arm_kinematic.urdf")
rng = np.random.default_rng(42)
out = HAL / "cpp" / "golden_fk.txt"
rows = []
for _ in range(200):
    q = rng.uniform(ik._lo, ik._hi)
    T = ik.fk(q)
    rows.append(" ".join(f"{v:.12g}" for v in list(q) + list(T[:3, :4].ravel())))
out.write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"{out}  ({len(rows)} 줄)")
