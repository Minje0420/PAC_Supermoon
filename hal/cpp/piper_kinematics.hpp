// AgileX Piper 기구학 + IK (C++).
//
// 규약
//   - 관절 순서: joint1 ... joint6 (rad). 그리퍼(joint7/8)는 IK 에 넣지 않는다
//   - TCP = **3D 펜촉**. 손가락 끝에서 펜 방향으로 12.5 cm, 펜은 그리퍼 축에서 바닥 쪽으로 15 도.
//     그릴 때(그리퍼를 쥐어 펜이 나올 때) 펜촉은 두 손가락 사이 거의 중심으로 본다.
//   - **쿼터니언 (0,0,0,1) = 그리기 자세**: 그리퍼를 정면(+x)에서 60 도 숙인 자세 (펜은 수평에서 75 도 아래).
//     SO-arm 도 단위 쿼터니언 = 그리기 자세(툴 수직 아래)라서, 같은 상위 명령이 두 로봇에서 같은 뜻이 된다.
//   - HAL 은 yaw_only 로 쓴다 (펜촉이 종이에 닿기만 하면 되므로 그리기 자세를 고정하고 수직축 회전만 따른다).
//     6축이라 자세 전체(solve_pose)도 풀 수 있다.
//   - 펜 장착이 바뀌면 tools/piper_pen_tcp.py 로 piper_model.hpp 를 다시 만든다.
//   - 그리퍼를 수평 가까이 두면 펜촉이 종이에 닿지 않는다 (손목을 낮추려면 joint5 를 한계 넘게 꺾어야 한다).
//
// 기구 사슬 상수와 관절 한계는 piper_model.hpp 에 있다 (URDF 에서 자동 생성).
#pragma once

#include "kin_math.hpp"
#include "piper_model.hpp"

#include <array>
#include <cstddef>

namespace piper {

using namespace halkin;
using Joints = std::array<double, kNumJoints>;

// 물리 한계의 90% 만 쓴다 (SO-arm, 다른 Piper 코드와 같은 값).
inline constexpr double kLimitMargin = 0.90;

inline const std::pair<Joints, Joints>& ik_limits()
{
    static const auto lim = margin_limits(kJointLo, kJointHi, kLimitMargin);
    return lim;
}
inline double joint_lo(std::size_t i) { return ik_limits().first[i]; }
inline double joint_hi(std::size_t i) { return ik_limits().second[i]; }

// 관절값 -> TCP(펜촉) frame (로봇 base 기준)
inline Frame forward_kinematics(const Joints& q) { return fk_chain(kChain, q); }

enum class IkStatus : int {
    Ok = 0,
    Unreachable = 1,  // 팔이 닿지 않는다 (또는 그 자세를 만들 수 없다)
    JointLimit = 2,   // 관절 한계에 걸렸다
};

inline const char* ik_status_note(IkStatus s)
{
    switch (s) {
        case IkStatus::Ok: return "";
        case IkStatus::Unreachable: return "ik_unreachable";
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

// 위치 + 자세 (쿼터니언 x,y,z,w) 를 만족하는 관절값. q_init 은 반드시 **직전 해**를 넣는다.
inline IkResult solve_pose(const Vec3& p_target, const std::array<double, 4>& quat, const Joints& q_init,
                           const IkConfig& cfg = IkConfig{})
{
    const auto& lim = ik_limits();
    const IkSolution<kNumJoints> s =
        solve_pose_ik(kChain, p_target, matrix_from_quat(quat), q_init, lim.first, lim.second, cfg);
    IkResult res;
    res.q = s.q;
    res.ok = s.ok;
    res.pos_err = s.pos_err;
    res.rot_err = s.rot_err;
    res.iterations = s.iterations;
    if (!s.ok) res.status = s.at_limit_mask ? IkStatus::JointLimit : IkStatus::Unreachable;
    return res;
}

// 위치 + yaw (그리기 자세 유지) 를 만족하는 관절값. 목표 쿼터니언의 기울기 성분은 버린다.
inline IkResult solve_yaw_only(const Vec3& p_target, double yaw, const Joints& q_init, const IkConfig& cfg = IkConfig{})
{
    return solve_pose(p_target, {0.0, 0.0, std::sin(yaw * 0.5), std::cos(yaw * 0.5)}, q_init, cfg);
}

// 그리기 자세 + yaw 0 으로 펜촉이 (0.30, 0, 0.02) 에 있는 자세 (종이 위 2 cm). 준비 자세 IK 의 시작값.
inline Joints ready_seed() { return {0.0, 1.1096, -0.7111, 0.0, 0.7359, 0.0}; }

}  // namespace piper
