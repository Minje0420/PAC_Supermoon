"""URDF 에서 루트 -> TCP 링크로 가는 관절 사슬과 관절 한계를 뽑아 C++ 헤더로 만든다.

왜 필요한가
    C++ HAL 은 런타임에 URDF 를 파싱하지 않는다 (RT 경로에 파일 I/O·할당을 넣지 않기 위해).
    대신 여기서 한 번 뽑아 상수 배열로 박아 넣는다. 로봇이 바뀌면 이 스크립트를 다시 돌린다.

    # SO-arm (기본값)
    python tools/gen_cpp_model.py so_arm/so_arm_kinematic.urdf cpp/so_arm_model.hpp
    # Piper
    python tools/gen_cpp_model.py piper/piper_kinematic.urdf cpp/piper_model.hpp \\
        --namespace piper --joints joint1,joint2,joint3,joint4,joint5,joint6
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

SO_ARM_JOINTS = "shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll"


def parse(urdf_path: Path, tcp_link: str):
    root = ET.parse(urdf_path).getroot()
    joints = []
    for j in root.findall("joint"):
        o = j.find("origin")
        a = j.find("axis")
        lim = j.find("limit")
        joints.append({
            "name": j.get("name"),
            "type": j.get("type"),
            "parent": j.find("parent").get("link"),
            "child": j.find("child").get("link"),
            "xyz": [float(v) for v in (o.get("xyz", "0 0 0").split() if o is not None else "0 0 0".split())],
            "rpy": [float(v) for v in (o.get("rpy", "0 0 0").split() if o is not None else "0 0 0".split())],
            "axis": [float(v) for v in (a.get("xyz", "1 0 0").split() if a is not None else "0 0 0".split())],
            "lower": float(lim.get("lower", "0")) if lim is not None else None,
            "upper": float(lim.get("upper", "0")) if lim is not None else None,
        })
    by_child = {j["child"]: j for j in joints}

    # TCP 링크에서 거꾸로 거슬러 올라가 사슬을 만든다
    chain, link = [], tcp_link
    while link in by_child:
        j = by_child[link]
        chain.append(j)
        link = j["parent"]
    chain.reverse()
    return chain, link  # link = 루트 링크 이름


def emit(chain, root_link, urdf_path: Path, ns: str, joint_names: list[str], tcp_link: str, cmd: str) -> str:
    by_name = {j["name"]: j for j in chain}
    lo = ", ".join(f"{by_name[n]['lower']:.9g}" for n in joint_names)
    hi = ", ".join(f"{by_name[n]['upper']:.9g}" for n in joint_names)
    lines = [
        "// 자동 생성 파일 — 직접 고치지 말 것.",
        f"//   원본 URDF : {urdf_path.name}",
        f"//   생성 명령 : {cmd}",
        "//",
        f"// base({root_link}) -> {tcp_link} 사슬. 각 단계는 고정 변환 하나 + (있으면) 회전관절 하나.",
        "#pragma once",
        "",
        '#include "kin_math.hpp"',
        "",
        "#include <array>",
        "#include <cstddef>",
        "",
        f"namespace {ns} {{",
        "",
        f"inline constexpr std::size_t kNumJoints = {len(joint_names)};",
        f"// 관절 순서: {', '.join(joint_names)}",
        "",
        "using Segment = halkin::Segment;",
        "",
        "// URDF 관절 한계 [rad]",
        f"inline constexpr double kJointLo[kNumJoints] = {{{lo}}};",
        f"inline constexpr double kJointHi[kNumJoints] = {{{hi}}};",
        "",
        f"inline constexpr std::array<Segment, {len(chain)}> kChain = {{{{",
    ]
    for j in chain:
        idx = joint_names.index(j["name"]) if j["name"] in joint_names else -1
        xyz = ", ".join(f"{v:.9g}" for v in j["xyz"])
        rpy = ", ".join(f"{v:.9g}" for v in j["rpy"])
        axis = ", ".join(f"{v:.9g}" for v in j["axis"])
        lines.append(f"    {{{{{xyz}}}, {{{rpy}}}, {{{axis}}}, {idx}}},  // {j['name']} ({j['type']})")
    lines += ["}};", "", f"}}  // namespace {ns}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urdf", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--namespace", default="so_arm")
    ap.add_argument("--joints", default=SO_ARM_JOINTS, help="관절 이름, 쉼표로 구분 (IK 관절 순서)")
    ap.add_argument("--tcp", default="tcp_link", help="사슬 끝 링크")
    a = ap.parse_args()
    joint_names = a.joints.split(",")

    chain, root_link = parse(a.urdf, a.tcp)
    found = [j["name"] for j in chain if j["name"] in joint_names]
    missing = [n for n in joint_names if n not in found]
    if missing:
        raise SystemExit(f"URDF 사슬에서 관절을 못 찾음: {missing}")
    bad = [j["name"] for j in chain if j["name"] not in joint_names and j["type"] != "fixed"]
    if bad:
        raise SystemExit(f"사슬에 목록에 없는 움직이는 관절이 있음: {bad}")
    cmd = f"python tools/gen_cpp_model.py <urdf> <이 파일> --namespace {a.namespace} --joints {a.joints} --tcp {a.tcp}"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(emit(chain, root_link, a.urdf, a.namespace, joint_names, a.tcp, cmd), encoding="utf-8")
    print(f"{a.urdf} -> {a.out}")
    print(f"  루트 링크 : {root_link}")
    print(f"  사슬 길이 : {len(chain)} 단계 (회전관절 {len(found)}개: {', '.join(found)})")


if __name__ == "__main__":
    main()
