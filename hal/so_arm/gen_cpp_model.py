"""URDF 에서 base -> tcp_link 로 가는 관절 사슬을 뽑아 C++ 헤더로 만든다.

왜 필요한가
    C++ HAL 은 런타임에 URDF 를 파싱하지 않는다 (RT 경로에 파일 I/O·할당을 넣지 않기 위해).
    대신 여기서 한 번 뽑아 상수 배열로 박아 넣는다. 로봇이 바뀌면 이 스크립트를 다시 돌린다.

    python so_arm/gen_cpp_model.py so_arm/so_arm_kinematic.urdf cpp/so_arm_model.hpp
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TCP_LINK = "tcp_link"


def parse(urdf_path: Path):
    root = ET.parse(urdf_path).getroot()
    joints = []
    for j in root.findall("joint"):
        o = j.find("origin")
        a = j.find("axis")
        joints.append({
            "name": j.get("name"),
            "type": j.get("type"),
            "parent": j.find("parent").get("link"),
            "child": j.find("child").get("link"),
            "xyz": [float(v) for v in (o.get("xyz", "0 0 0").split() if o is not None else "0 0 0".split())],
            "rpy": [float(v) for v in (o.get("rpy", "0 0 0").split() if o is not None else "0 0 0".split())],
            "axis": [float(v) for v in (a.get("xyz", "1 0 0").split() if a is not None else "0 0 0".split())],
        })
    by_child = {j["child"]: j for j in joints}

    # tcp_link 에서 거꾸로 거슬러 올라가 사슬을 만든다
    chain, link = [], TCP_LINK
    while link in by_child:
        j = by_child[link]
        chain.append(j)
        link = j["parent"]
    chain.reverse()
    return chain, link  # link = 루트 링크 이름


def emit(chain, root_link, urdf_path: Path) -> str:
    lines = [
        "// 자동 생성 파일 — 직접 고치지 말 것.",
        f"//   원본 URDF : {urdf_path.name}",
        "//   생성 명령 : python so_arm/gen_cpp_model.py <urdf> <이 파일>",
        "//",
        f"// base({root_link}) -> {TCP_LINK} 사슬. 각 단계는 고정 변환 하나 + (있으면) 회전관절 하나.",
        "#pragma once",
        "",
        "#include <array>",
        "#include <cstddef>",
        "",
        "namespace so_arm {",
        "",
        f"inline constexpr std::size_t kNumJoints = {len(JOINT_NAMES)};",
        "",
        "struct Segment {",
        "    double xyz[3];     // 부모 링크 기준 위치",
        "    double rpy[3];     // 부모 링크 기준 고정 회전 (roll, pitch, yaw)",
        "    double axis[3];    // 회전축 (joint_index < 0 이면 의미 없음)",
        "    int joint_index;   // 이 단계에서 도는 관절 번호, 고정 관절이면 -1",
        "};",
        "",
        f"inline constexpr std::array<Segment, {len(chain)}> kChain = {{{{",
    ]
    for j in chain:
        idx = JOINT_NAMES.index(j["name"]) if j["name"] in JOINT_NAMES else -1
        xyz = ", ".join(f"{v:.9g}" for v in j["xyz"])
        rpy = ", ".join(f"{v:.9g}" for v in j["rpy"])
        axis = ", ".join(f"{v:.9g}" for v in j["axis"])
        lines.append(f"    {{{{{xyz}}}, {{{rpy}}}, {{{axis}}}, {idx}}},  // {j['name']} ({j['type']})")
    lines += ["}};", "", "}  // namespace so_arm", ""]
    return "\n".join(lines)


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        raise SystemExit(1)
    urdf_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    chain, root_link = parse(urdf_path)
    found = [j["name"] for j in chain if j["name"] in JOINT_NAMES]
    missing = [n for n in JOINT_NAMES if n not in found]
    if missing:
        raise SystemExit(f"URDF 사슬에서 관절을 못 찾음: {missing}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(emit(chain, root_link, urdf_path), encoding="utf-8")
    print(f"{urdf_path} -> {out_path}")
    print(f"  루트 링크 : {root_link}")
    print(f"  사슬 길이 : {len(chain)} 단계 (회전관절 {len(found)}개: {', '.join(found)})")


if __name__ == "__main__":
    main()
