"""URDF 에서 <visual>, <collision> (3D 모양 파일)을 지워 '계산 전용' URDF 를 만든다.

FK/IK 는 관절 위치와 축만 쓰기 때문에 모양 파일(STL)이 없어도 결과가 똑같다.
대신 STL 수십 MB 를 들고 다닐 필요가 없어진다.

    python tools/make_kinematic_urdf.py 원본.urdf 결과.urdf
    # TCP 링크가 없는 URDF 면 고정 관절로 붙인다 (Piper)
    python tools/make_kinematic_urdf.py piper.urdf piper_kinematic.urdf \\
        --tcp-parent gripper_base --tcp-xyz 0 0 0.1358 --tcp-rpy 0 3.141592653589793 0
"""
import argparse
import re

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--tcp-parent", help="tcp_link 를 붙일 부모 링크 (없으면 붙이지 않는다)")
ap.add_argument("--tcp-xyz", type=float, nargs=3, default=[0.0, 0.0, 0.0])
ap.add_argument("--tcp-rpy", type=float, nargs=3, default=[0.0, 0.0, 0.0])
a = ap.parse_args()

text = open(a.src, encoding="utf-8").read()
for tag in ("visual", "collision"):
    text = re.sub(rf"<{tag}\b.*?</{tag}>", "", text, flags=re.S)
if a.tcp_parent:
    if 'name="tcp_link"' in text:
        raise SystemExit("이미 tcp_link 가 있다")
    xyz = " ".join(f"{v:.12g}" for v in a.tcp_xyz)
    rpy = " ".join(f"{v:.12g}" for v in a.tcp_rpy)
    tcp = (f'  <link name="tcp_link" />\n'
           f'  <joint name="{a.tcp_parent}_to_tcp" type="fixed">\n'
           f'    <origin xyz="{xyz}" rpy="{rpy}" />\n'
           f'    <parent link="{a.tcp_parent}" />\n'
           f'    <child link="tcp_link" />\n'
           f'  </joint>\n')
    text = text.replace("</robot>", tcp + "</robot>")
open(a.dst, "w", encoding="utf-8").write(text)
print(f"{a.src} -> {a.dst}  (mesh 참조 {text.count('<mesh')}개 남음)")
