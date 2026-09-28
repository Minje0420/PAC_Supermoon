"""URDF 에서 <visual>, <collision> (3D 모양 파일)을 지워 '계산 전용' URDF 를 만든다.

FK/IK 는 관절 위치와 축만 쓰기 때문에 모양 파일(STL)이 없어도 결과가 똑같다.
대신 STL 수십 MB 를 들고 다닐 필요가 없어진다.

    python make_kinematic_urdf.py 원본.urdf 결과.urdf
"""
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
for tag in ("visual", "collision"):
    text = re.sub(rf"<{tag}\b.*?</{tag}>", "", text, flags=re.S)
open(dst, "w", encoding="utf-8").write(text)
print(f"{src} -> {dst}  (mesh 참조 {text.count('<mesh')}개 남음)")
