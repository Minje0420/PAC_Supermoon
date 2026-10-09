"""Piper C++ FK 검증용 기준값 생성 (placo FK = 정답).

    python tests/gen_golden_fk_piper.py          -> cpp/golden_fk_piper.txt
한 줄 = 관절 6개 + TCP 변환행렬 3x4 (행 우선) 12개.
"""
from pathlib import Path

import numpy as np
import placo

HAL = Path(__file__).resolve().parents[1]
URDF = HAL / "piper" / "piper_kinematic.urdf"
JOINTS = [f"joint{i}" for i in range(1, 7)]
LO = np.array([-2.618, 0.0, -2.967, -1.745, -1.22, -2.0944])
HI = np.array([2.618, 3.14, 0.0, 1.745, 1.22, 2.0944])

robot = placo.RobotWrapper(str(URDF))
rng = np.random.default_rng(42)
rows = []
for _ in range(200):
    q = rng.uniform(LO, HI)
    for name, v in zip(JOINTS, q):
        robot.set_joint(name, float(v))
    robot.update_kinematics()
    T = robot.get_T_world_frame("tcp_link")
    rows.append(" ".join(f"{v:.12g}" for v in list(q) + list(T[:3, :4].ravel())))
out = HAL / "cpp" / "golden_fk_piper.txt"
out.write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"{out}  ({len(rows)} 줄)")
