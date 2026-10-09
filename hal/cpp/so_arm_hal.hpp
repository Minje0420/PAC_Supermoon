// SO-arm HAL (C++). 본체는 arm_hal.hpp 의 halarm::ArmHal, 여기는 SO-arm 특성과 기본값만 둔다.
//
//   - 5축이라 orientation = yaw_only: 목표 쿼터니언에서 yaw 만 뽑아 쓰고 툴은 수직 아래로 유지한다
//   - 그리퍼 = 3D 펜 방아쇠: URDF gripper 관절 0 rad (편다) / 5.236 rad (쥔다, 토출)
//
// 버스는 JointBus 인터페이스로 갈아끼운다.
//   SimJointBus     : 모터 없이 도는 가짜 버스 (지금)
//   FeetechJointBus : 실제 서보 (platform/feetech_bus.cpp 를 가져와 구현 예정)
// 이 구조라서 "같은 상위 명령으로 시뮬레이터와 실로봇을 모두 제어" 시연이 그대로 된다.
#pragma once

#include "arm_hal.hpp"
#include "so_arm_kinematics.hpp"

namespace so_arm {

struct SoArmRobot {
    static constexpr std::size_t N = kNumJoints;
    using Joints = so_arm::Joints;

    struct Ik {
        Joints q{};
        bool ok = false;
        const char* note = "";
        IkResult detail{};
    };

    static Frame fk(const Joints& q) { return forward_kinematics(q); }
    static double lo(std::size_t i) { return joint_lo(i); }
    static double hi(std::size_t i) { return joint_hi(i); }
    static Ik solve(const Vec3& p, const std::array<double, 4>& quat, const Joints& seed, const IkConfig& cfg)
    {
        const IkResult r = solve_yaw_only(p, yaw_from_quat(quat), seed, cfg);  // 기울기는 버린다
        return Ik{r.q, r.ok, ik_status_note(r.status), r};
    }
    static Joints ready_seed() { return {0.0, -0.6, 0.9, 1.0, 0.0}; }
};

using JointBus = halarm::JointBus<kNumJoints>;

// 가짜 버스 기본값: 읽기/쓰기 시간은 Feetech 실측 (sync_read 위치 6개 ≈ 0.91 ms, sync_write ≈ 0.26 ms)
struct SimBusParams : halarm::SimBusParams<kNumJoints> {
    SimBusParams()
    {
        read_us = 900;
        write_us = 300;
        initial = {0.0, -0.6, 0.9, 1.0, 0.0};
    }
};

class SimJointBus : public halarm::SimJointBus<kNumJoints> {
public:
    explicit SimJointBus(const SimBusParams& p = SimBusParams{}) : halarm::SimJointBus<kNumJoints>(p) {}
};

struct SoArmHalParams : halarm::ArmHalParams {
    SoArmHalParams()
    {
        ready_point = {0.20, 0.0, -0.04};
        gripper_open = 0.0;
        gripper_closed = 5.235988;  // URDF gripper 상한. 실기에서 펜이 눌리는 각도로 맞춘다
    }
};

class SoArmHal : public halarm::ArmHal<SoArmRobot> {
public:
    SoArmHal(const ctl::RobotCapabilities& caps, JointBus& bus, const SoArmHalParams& p = SoArmHalParams{})
        : halarm::ArmHal<SoArmRobot>(caps, bus, p)
    {
    }
};

}  // namespace so_arm
