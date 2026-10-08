"""Live, read-only leader alignment display before explicit activation."""

import os
import select
import sys
import termios
import tty

from .safety import SafetyError, finite

JOINTS = (
    ("shoulder_pan", "베이스 회전"),
    ("shoulder_lift", "어깨"),
    ("elbow_flex", "팔꿈치"),
    ("wrist_flex", "손목 굽힘"),
    ("wrist_roll", "손목 회전"),
)
TOLERANCE = 5.0


def corrections(target, current):
    # No angle wrapping: the activation gate uses the same calibrated degrees
    # that will be sent to the follower, including wrist_roll.
    return {
        name: finite(current[f"{name}.pos"]) - finite(target[f"{name}.pos"])
        for name, _ in JOINTS
    }


def aligned(target, current):
    return all(abs(value) <= TOLERANCE for value in corrections(target, current).values())


def bar(value, half_width=15, extent=90.0):
    cells = ["."] * (2 * half_width + 1)
    cells[half_width] = "|"
    offset = round(min(1.0, abs(value) / extent) * half_width)
    if value != 0:
        offset = max(1, offset)
    for distance in range(1, offset + 1):
        cells[half_width + (distance if value > 0 else -distance)] = "="
    cells[half_width + (offset if value >= 0 else -offset)] = "o"
    return "[" + "".join(cells) + "]"


def render(target, current, note=""):
    delta = corrections(target, current)
    ready = all(abs(value) <= TOLERANCE for value in delta.values())
    lines = [
        "리더 / 팔로워 자세 정렬 — 리더를 움직여 맞추세요",
        "중앙 0° = 일치 | 왼쪽(-) 각도 감소 / 오른쪽(+) 각도 증가",
        "좌우는 관절 각도 부호입니다. 화면/공간상의 좌우가 아닙니다.",
        "바 눈금: -90° ... 0° ... +90° (넘는 값은 숫자로 확인)",
        "",
    ]
    for name, label in JOINTS:
        value = delta[name]
        status = "OK" if abs(value) <= TOLERANCE else ("-> 증가" if value > 0 else "<- 감소")
        lines.extend([
            f"{label} ({name})  L={target[name + '.pos']:+.1f}°  F={current[name + '.pos']:+.1f}°",
            f"  {bar(value)}  리더 {value:+.1f}°  {status}",
        ])
    leader_open = finite(target["gripper.pos"])
    follower_open = finite(current["gripper.pos"])
    lines.extend([
        "",
        f"그리퍼 열림: 리더 {leader_open:.1f}% / 팔로워 {follower_open:.1f}%",
        "리더를 열었을 때 100%인지 확인. 반대면 q 후 --invert-leader-gripper 사용.",
        "정렬 완료: Enter로 시작" if ready else "정렬 중: 모든 팔 관절이 ±5° 이내여야 시작 가능",
        "q: 종료 | 자동 갱신 (약 5회/초) | 그리퍼 %는 정렬 판정에 포함하지 않음",
        note,
    ])
    return "\n".join(lines)


def wait_for_alignment(leader, robot):
    """Return True only after Enter and a fresh, valid alignment sample.

    This function never activates a motor. Terminal settings are restored even
    on a read failure or Ctrl+C so the caller can perform normal cleanup.
    """
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise SafetyError("Live alignment requires an interactive terminal")
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    note = ""
    try:
        tty.setcbreak(fd)
        termios.tcflush(fd, termios.TCIFLUSH)
        sys.stdout.write("\033[?1049h\033[?25l")
        while True:
            target, current = leader.get_action(), robot.get_observation()
            frame = render(target, current, note)
            sys.stdout.write("\033[H" + frame.replace("\n", "\033[K\n") + "\033[K\033[J")
            sys.stdout.flush()
            readable, _, _ = select.select([fd], [], [], 0.2)
            if not readable:
                continue
            key = os.read(fd, 1)
            if key in (b"", b"q", b"Q"):
                return False
            if key in (b"\r", b"\n"):
                # Discard queued Enter repeats; a failed attempt cannot turn
                # into automatic activation when the arms become aligned.
                termios.tcflush(fd, termios.TCIFLUSH)
                target, current = leader.get_action(), robot.get_observation()
                if aligned(target, current):
                    return True
                note = "아직 ±5° 밖인 관절이 있습니다. 정렬 후 Enter를 다시 누르세요."
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, original)
        finally:
            sys.stdout.write("\033[?25h\033[?1049l")
            sys.stdout.flush()
