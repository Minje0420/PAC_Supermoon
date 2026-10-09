// 자동 생성 파일 — 직접 고치지 말 것.
//   원본 URDF : piper_kinematic.urdf
//   생성 명령 : python tools/gen_cpp_model.py <urdf> <이 파일> --namespace piper --joints joint1,joint2,joint3,joint4,joint5,joint6 --tcp tcp_link
//
// base(dummy_link) -> tcp_link 사슬. 각 단계는 고정 변환 하나 + (있으면) 회전관절 하나.
#pragma once

#include "kin_math.hpp"

#include <array>
#include <cstddef>

namespace piper {

inline constexpr std::size_t kNumJoints = 6;
// 관절 순서: joint1, joint2, joint3, joint4, joint5, joint6

using Segment = halkin::Segment;

// URDF 관절 한계 [rad]
inline constexpr double kJointLo[kNumJoints] = {-2.618, 0, -2.967, -1.745, -1.22, -2.0944};
inline constexpr double kJointHi[kNumJoints] = {2.618, 3.14, 0, 1.745, 1.22, 2.0944};

inline constexpr std::array<Segment, 9> kChain = {{
    {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, -1},  // base_to_dummy (fixed)
    {{0, 0, 0.123}, {0, 0, 0}, {0, 0, 1}, 0},  // joint1 (revolute)
    {{0, 0, 0}, {1.5708, -0.1359, -3.1416}, {0, 0, 1}, 1},  // joint2 (revolute)
    {{0.28503, 0, 0}, {0, 0, -1.7939}, {0, 0, 1}, 2},  // joint3 (revolute)
    {{-0.021984, -0.25075, 0}, {1.5708, 0, 0}, {0, 0, 1}, 3},  // joint4 (revolute)
    {{0, 0, 0}, {-1.5708, 0, 0}, {0, 0, 1}, 4},  // joint5 (revolute)
    {{8.8259e-05, -0.091, 0}, {1.5708, 0, 0}, {0, 0, 1}, 5},  // joint6 (revolute)
    {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, -1},  // joint6_to_gripper_base (fixed)
    {{0.0323523806, 0, 0.256540728}, {3.14159265, -0.523598776, 3.14159265}, {0, 0, 0}, -1},  // gripper_base_to_tcp (fixed)
}};

}  // namespace piper
