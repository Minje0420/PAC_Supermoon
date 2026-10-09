// AgileX Piper HAL (C++). 본체는 arm_hal.hpp 의 halarm::ArmHal, 여기는 Piper 특성과 기본값만 둔다.
//
//   - TCP = 3D 펜촉. 쿼터니언 (0,0,0,1) = 그리기 자세 (그리퍼 60 도 숙임), yaw 0 = 정면.
//     SO-arm 도 단위 쿼터니언 = 그리기 자세라서 같은 상위 명령이 같은 뜻 (이종 로봇 HAL)
//   - orientation = yaw_only: 그리기 자세를 유지하고 yaw 만 따른다 (펜촉이 닿기만 하면 되므로)
//   - 그리퍼 = 3D 펜 방아쇠: eef=1 이면 gripper_closed 폭으로 쥔다, 0 이면 gripper_open 폭으로 편다 [m]
//
// 버스
//   PiperCanBus (piper_can_bus.hpp) : 실제 Piper (SocketCAN, can0 1 Mbps)
//   SimJointBus                     : 모터 없이 도는 가짜 버스
#pragma once

#include "arm_hal.hpp"
#include "piper_kinematics.hpp"

namespace piper {

struct PiperRobot {
    static constexpr std::size_t N = kNumJoints;
    using Joints = piper::Joints;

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
    static Joints ready_seed() { return piper::ready_seed(); }
};

using JointBus = halarm::JointBus<kNumJoints>;

// 가짜 버스 기본값: Piper 가 전원을 켰을 때의 접힌 자세(모든 관절 0)에서 출발. CAN 은 읽기가 기다리지 않는다.
struct SimBusParams : halarm::SimBusParams<kNumJoints> {
    SimBusParams()
    {
        read_us = 100;
        write_us = 700;  // 프레임 5 개 x 약 130 bit @ 1 Mbps
        initial = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    }
};

class SimJointBus : public halarm::SimJointBus<kNumJoints> {
public:
    explicit SimJointBus(const SimBusParams& p = SimBusParams{}) : halarm::SimJointBus<kNumJoints>(p) {}
};

struct PiperHalParams : halarm::ArmHalParams {
    PiperHalParams()
    {
        ready_point = {0.30, 0.0, 0.02};  // 펜촉이 종이(바닥면 -0.008 m) 위 약 3 cm
        // 펜을 어떻게 쥐는지에 따라 실기에서 맞춘다. SDK 그리퍼 범위는 0~0.07 m.
        gripper_open = 0.07;
        gripper_closed = 0.0;
    }
};

class PiperHal : public halarm::ArmHal<PiperRobot> {
public:
    PiperHal(const ctl::RobotCapabilities& caps, JointBus& bus, const PiperHalParams& p = PiperHalParams{})
        : halarm::ArmHal<PiperRobot>(caps, bus, p)
    {
    }
};

}  // namespace piper
