// 자동 생성 파일 — 직접 고치지 말 것.
//   원본 URDF : so_arm_kinematic.urdf
//   생성 명령 : python so_arm/gen_cpp_model.py <urdf> <이 파일>
//
// base(base_link) -> tcp_link 사슬. 각 단계는 고정 변환 하나 + (있으면) 회전관절 하나.
#pragma once

#include <array>
#include <cstddef>

namespace so_arm {

inline constexpr std::size_t kNumJoints = 5;

struct Segment {
    double xyz[3];     // 부모 링크 기준 위치
    double rpy[3];     // 부모 링크 기준 고정 회전 (roll, pitch, yaw)
    double axis[3];    // 회전축 (joint_index < 0 이면 의미 없음)
    int joint_index;   // 이 단계에서 도는 관절 번호, 고정 관절이면 -1
};

inline constexpr std::array<Segment, 7> kChain = {{
    {{0.0388353, -8.97657e-09, 0.0624}, {3.14159, 4.18253e-17, -3.14159}, {0, 0, 1}, 0},  // shoulder_pan (revolute)
    {{-0.0303992, -0.0182778, -0.0542}, {-1.5708, -1.5708, 0}, {0, 0, 1}, 1},  // shoulder_lift (revolute)
    {{-0.11257, -0.028, 1.73763e-16}, {-3.63608e-16, 8.74301e-16, 1.5708}, {0, 0, 1}, 2},  // elbow_flex (revolute)
    {{-0.1349, 0.0052, 3.62355e-17}, {4.02456e-15, 8.67362e-16, -1.5708}, {0, 0, 1}, 3},  // wrist_flex (revolute)
    {{5.55112e-17, -0.0611, 0.0181}, {1.5708, 0.0486795, 3.14159}, {0, 0, 1}, 4},  // wrist_roll (revolute)
    {{0, 0, -0.01}, {0, 0, 1.5707963}, {0, 0, 0}, -1},  // wrist_to_new_gripper (fixed)
    {{0, 0, -0.14}, {0, 0, 0}, {0, 0, 0}, -1},  // root_to_tcp (fixed)
}};

}  // namespace so_arm
