// SO-arm 기구학 + yaw_only IK (C++). Python 쪽 so_arm/yaw_only_ik.py 와 같은 계산.
//
// 규약
//   - 관절 순서: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll (rad)
//   - 툴이 수직 아래를 향하는 자세 = 쿼터니언 (0,0,0,1). 거기에 월드 z 회전(yaw)만 얹는다.
//   - 계산 본체(FK, DLS IK, 행렬 연산)는 kin_math.hpp 에 있고 Piper 와 같이 쓴다.
//
// 기구 사슬 상수와 관절 한계는 so_arm_model.hpp 에 있다 (URDF 에서 자동 생성).
#pragma once

#include "kin_math.hpp"
#include "so_arm_model.hpp"

#include <array>
#include <cstddef>

namespace so_arm {

using namespace halkin;
using Joints = std::array<double, kNumJoints>;

inline constexpr double kLimitMargin = 0.90;  // 물리 한계의 90% 만 쓴다

inline const std::pair<Joints, Joints>& ik_limits()
{
    static const auto lim = margin_limits(kJointLo, kJointHi, kLimitMargin);
    return lim;
}
inline double joint_lo(std::size_t i) { return ik_limits().first[i]; }
inline double joint_hi(std::size_t i) { return ik_limits().second[i]; }

// 관절값 -> TCP frame (로봇 base 기준)
inline Frame forward_kinematics(const Joints& q) { return fk_chain(kChain, q); }

// 툴이 향하는 단위벡터 (수직 아래면 {0,0,-1})
inline Vec3 tool_direction(const Joints& q)
{
    const Frame f = forward_kinematics(q);
    return {-f.R[2], -f.R[5], -f.R[8]};
}

// --------------------------------------------------------------------------
// yaw_only IK
// --------------------------------------------------------------------------
enum class IkStatus : int {
    Ok = 0,
    Unreachable = 1,     // 팔이 닿지 않는다
    YawOutOfRange = 2,   // wrist_roll 한계 -> 그 yaw 를 만들 수 없다
    JointLimit = 3,      // 다른 관절이 한계에 걸렸다
};

inline const char* ik_status_note(IkStatus s)
{
    switch (s) {
        case IkStatus::Ok: return "";
        case IkStatus::Unreachable: return "ik_unreachable";
        case IkStatus::YawOutOfRange: return "yaw_out_of_range";
        case IkStatus::JointLimit: return "ik_joint_limit";
    }
    return "ik_failed";
}

struct IkResult {
    Joints q{};
    bool ok = false;
    double pos_err = 0.0;  // [m]
    double rot_err = 0.0;  // [rad]
    int iterations = 0;
    IkStatus status = IkStatus::Ok;
};

// 위치 + yaw 를 만족하는 관절값 (툴은 수직 아래). q_init 은 반드시 **직전 해**를 넣는다.
inline IkResult solve_yaw_only(const Vec3& p_target, double yaw, const Joints& q_init,
                               const IkConfig& cfg = IkConfig{})
{
    const auto& lim = ik_limits();
    const IkSolution<kNumJoints> s = solve_pose_ik(kChain, p_target, mat_rot_z(yaw), q_init, lim.first, lim.second, cfg);
    IkResult res;
    res.q = s.q;
    res.ok = s.ok;
    res.pos_err = s.pos_err;
    res.rot_err = s.rot_err;
    res.iterations = s.iterations;
    if (!s.ok) {
        if (s.at_limit_mask & (1u << 4)) res.status = IkStatus::YawOutOfRange;
        else res.status = (s.at_limit_mask & 0xFu) ? IkStatus::JointLimit : IkStatus::Unreachable;
    }
    return res;
}

}  // namespace so_arm
