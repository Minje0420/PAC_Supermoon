// SO-arm HAL (C++). 제어 계층의 ctl::ThreadedHal 을 상속해 TODO 3 개를 채운 것.
//
//   connect()     : 버스 열기 + 현재 관절값 읽기 (IK 시작값이 된다)
//   poll_once()   : 관절값 읽기 -> FK -> base→world -> RobotState
//   write_once()  : world→base -> yaw_only IK -> 관절 목표 쓰기 + eef 출력
//
// 버스는 JointBus 인터페이스로 갈아끼운다.
//   SimJointBus     : 모터 없이 도는 가짜 버스 (지금)
//   FeetechJointBus : 실제 서보 (platform/feetech_bus.cpp 를 가져와 구현 예정)
// 이 구조라서 "같은 상위 명령으로 시뮬레이터와 실로봇을 모두 제어" 시연이 그대로 된다.
#pragma once

#include "so_arm_kinematics.hpp"

#include "ctl/hal/threaded_hal.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <thread>

namespace so_arm {

// --------------------------------------------------------------------------
// 버스 인터페이스 — 로봇마다 이것만 새로 구현한다
// --------------------------------------------------------------------------
class JointBus {
public:
    virtual ~JointBus() = default;
    virtual bool open(std::string& err) = 0;
    virtual void close() {}
    // 관절값을 읽는다. t_ns 에는 **실제로 읽은 시각**을 넣는다 (지연 보정이 이 값을 쓴다).
    virtual bool read(Joints& q, std::int64_t& t_ns) = 0;
    // 관절 목표와 EEF(펌프/그리퍼) 신호를 내보낸다.
    virtual bool write(const Joints& q, int eef) = 0;
};

// --------------------------------------------------------------------------
// 가짜 버스 — 모터 없이 HAL 전체를 돌려보기 위한 것
//   * 목표 관절값을 속도 한계 안에서 따라간다 (서보 추종 흉내)
//   * 읽기/쓰기에 실제 Feetech 버스만큼 시간을 쓴다 (기본 0.9 ms / 0.3 ms)
//     -> "느린 버스 + 1 kHz 상위 루프" 상황이 그대로 재현된다
// --------------------------------------------------------------------------
struct SimBusParams {
    double joint_speed = 3.0;       // [rad/s] 서보 추종 속도
    double noise_rad = 0.0;         // 측정 잡음
    int read_us = 900;              // 실측: sync_read 위치 6개 ≈ 0.91 ms
    int write_us = 300;             // 추정: sync_write ≈ 0.26 ms
    Joints initial{0.0, -0.6, 0.9, 1.0, 0.0};
};

class SimJointBus : public JointBus {
public:
    explicit SimJointBus(const SimBusParams& p = SimBusParams{}) : p_(p), q_(p.initial), target_(p.initial) {}

    bool open(std::string& err) override
    {
        (void)err;
        last_ = std::chrono::steady_clock::now();
        return true;
    }

    bool read(Joints& q, std::int64_t& t_ns) override
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::microseconds(p_.read_us));  // 버스 트랜잭션 시간
        step_();
        // 측정 시각은 트랜잭션의 **중간**으로 잡는다 (끝 시각보다 정확하다)
        const auto mid = t0 + std::chrono::microseconds(p_.read_us / 2);
        t_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(mid.time_since_epoch()).count();
        q = q_;
        if (p_.noise_rad > 0.0) {
            std::normal_distribution<double> n(0.0, p_.noise_rad);
            for (double& v : q) v += n(rng_);
        }
        return true;
    }

    bool write(const Joints& q, int eef) override
    {
        std::this_thread::sleep_for(std::chrono::microseconds(p_.write_us));
        target_ = q;
        eef_ = eef;
        return true;
    }

    const Joints& actual() const { return q_; }
    int eef() const { return eef_; }

private:
    void step_()
    {
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        const double max_d = p_.joint_speed * dt;
        for (std::size_t i = 0; i < kNumJoints; ++i) {
            const double d = target_[i] - q_[i];
            q_[i] += std::clamp(d, -max_d, max_d);
        }
    }

    SimBusParams p_;
    Joints q_, target_;
    int eef_ = 0;
    std::chrono::steady_clock::time_point last_{};
    std::mt19937 rng_{0};
};

// --------------------------------------------------------------------------
// HAL 본체
// --------------------------------------------------------------------------
class SoArmHal : public ctl::ThreadedHal {
public:
    // base_in_world: 로봇 base 가 월드에서 어디에 있는지 (지금은 같은 원점으로 둔다)
    SoArmHal(const ctl::RobotCapabilities& caps, JointBus& bus, const Vec3& base_in_world = {0.0, 0.0, 0.0})
        : ctl::ThreadedHal(caps), bus_(bus), base_p_(base_in_world)
    {
    }

    // 마지막 IK 결과 (디버그/시연용)
    const IkResult& last_ik() const { return last_ik_; }

protected:
    // ---- TODO 1: 연결 ----
    bool connect(std::string& err) override
    {
        if (!bus_.open(err)) return false;
        std::int64_t t_ns = 0;
        if (!bus_.read(q_now_, t_ns)) {
            err = "첫 관절값 읽기 실패";
            return false;
        }
        q_cmd_ = q_now_;  // IK 시작값 = 실제 현재 자세 (0 에서 시작하면 엉뚱한 해로 빠진다)
        return true;
    }

    // ---- TODO 2: 상태 읽기 ----
    bool poll_once(ctl::RobotState& out) override
    {
        std::int64_t t_ns = 0;
        if (!bus_.read(q_now_, t_ns)) return false;

        const Frame f = forward_kinematics(q_now_);
        const auto quat = quat_from_matrix(f.R);
        out.t_ns = t_ns;                       // 버스에서 실제로 읽은 시각
        out.pose.p = {f.p[0] + base_p_[0], f.p[1] + base_p_[1], f.p[2] + base_p_[2]};  // base -> world
        out.pose.q = {quat[0], quat[1], quat[2], quat[3]};
        out.wrench = ctl::Vec6{};              // 힘 센서 없음 (caps.supports_force = false)
        out.ok = true;

        // 관절 공간 보호는 HAL 몫이다 (CPP_FAST_PATH.md §9 결정 2)
        for (std::size_t i = 0; i < kNumJoints; ++i) {
            if (q_now_[i] <= joint_lo(i) - 0.02 || q_now_[i] >= joint_hi(i) + 0.02) {
                out.ok = false;
                out.set_note("joint_out_of_range");
            }
        }
        // IK 실패는 **해결될 때까지 유지**한다.
        // ThreadedHal 의 pending_note 는 그 사이클 한 번만 올라가므로, 명령이 한동안
        // 갱신되지 않으면 사유가 지워진 채 ok=true 로 보인다. 제어 계층은 연속 N 회를 보고
        // FAULT 로 가므로, 여기서 붙잡고 있어야 확실히 멈춘다. (성공한 IK 가 지운다)
        if (ik_note_[0] != '\0') {
            out.ok = false;
            out.set_note(ik_note_);
        }
        return true;
    }

    // ---- TODO 3: 명령 쓰기 ----
    bool write_once(const ctl::Pose& target, int eef) override
    {
        const Vec3 p_base{target.p[0] - base_p_[0], target.p[1] - base_p_[1], target.p[2] - base_p_[2]};
        const double yaw = yaw_from_quat({target.q[0], target.q[1], target.q[2], target.q[3]});

        last_ik_ = solve_yaw_only(p_base, yaw, q_cmd_);  // 시작값 = 직전 해
        if (!last_ik_.ok) {
            std::strncpy(ik_note_, ik_status_note(last_ik_.status), sizeof(ik_note_) - 1);
            return false;  // 조용히 넘기지 않는다 -> 제어 계층이 FAULT 로 멈춘다
        }
        ik_note_[0] = '\0';  // 정상 해가 나왔으므로 이상 상태 해제
        q_cmd_ = last_ik_.q;
        return bus_.write(q_cmd_, eef);
    }

private:
    JointBus& bus_;
    Vec3 base_p_;
    Joints q_now_{};   // 마지막으로 읽은 실제 관절값
    Joints q_cmd_{};   // 마지막으로 보낸 관절 목표 (= 다음 IK 의 시작값)
    IkResult last_ik_{};
    char ik_note_[48] = "";
};

}  // namespace so_arm
