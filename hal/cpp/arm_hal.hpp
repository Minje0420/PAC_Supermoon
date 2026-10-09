// 관절형 팔 공통 HAL (C++). 제어 계층의 ctl::ThreadedHal 을 상속해 TODO 3 개를 채운 것.
// SO-arm (so_arm_hal.hpp) 과 Piper (piper_hal.hpp) 가 같은 코드를 쓴다. 로봇마다 다른 것은
//   - Robot 특성 (관절 수, FK, IK, 관절 한계, 준비 자세 IK 시작값)  -> 템플릿 인자
//   - 버스 (JointBus<N>: Feetech 직렬, Piper CAN, 가짜 버스)          -> 생성자 인자
//   - 수치 (준비 자세, 그리퍼 각도/폭, 관절 속도 한계)                 -> ArmHalParams
//
//   connect()     : 버스 열기 + 현재 관절값 읽기 + 준비 자세로 천천히 이동 (IK 시작값이 된다)
//   poll_once()   : 관절값 읽기 -> FK -> base→world -> RobotState
//   write_once()  : world→base -> IK -> 관절 스텝 제한 -> 관절 목표 쓰기 + 그리퍼 출력
//
// eef 신호: 1 = 그리퍼를 쥔다 = 3D 펜이 토출한다, 0 = 그리퍼를 편다 = 멈춤.
// 제어 계층은 멈추면(FAULT 등) eef=0 을 보내므로 펜도 같이 멈춘다.
#pragma once

#include "kin_math.hpp"

#include "ctl/hal/threaded_hal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <thread>

namespace halarm {

using halkin::Vec3;

// --------------------------------------------------------------------------
// 버스 인터페이스 — 로봇마다 이것만 새로 구현한다
// --------------------------------------------------------------------------
template <std::size_t N>
class JointBus {
public:
    using Joints = std::array<double, N>;
    virtual ~JointBus() = default;
    virtual bool open(std::string& err) = 0;
    virtual void close() {}
    // 관절값 [rad] 을 읽는다. t_ns 에는 **실제로 읽은 시각**을 넣는다 (지연 보정이 이 값을 쓴다).
    virtual bool read(Joints& q, std::int64_t& t_ns) = 0;
    // 팔 관절 목표 [rad] 와 그리퍼 목표를 내보낸다 (그리퍼 단위는 로봇마다: SO-arm rad, Piper m).
    virtual bool write(const Joints& q, double gripper) = 0;
    // 로봇이 스스로 알려 온 이상 (서보 에러, 비상정지 등). 없으면 nullptr.
    virtual const char* fault() const { return nullptr; }
};

// --------------------------------------------------------------------------
// 가짜 버스 — 모터 없이 HAL 전체를 돌려보기 위한 것
//   * 목표 관절값을 속도 한계 안에서 따라간다 (서보 추종 흉내)
//   * 읽기/쓰기에 실제 버스만큼 시간을 쓴다 -> "느린 버스 + 1 kHz 상위 루프" 상황이 그대로 재현된다
// --------------------------------------------------------------------------
template <std::size_t N>
struct SimBusParams {
    double joint_speed = 3.0;       // [rad/s] 서보 추종 속도
    double noise_rad = 0.0;         // 측정 잡음
    int read_us = 900;
    int write_us = 300;
    std::array<double, N> initial{};
};

template <std::size_t N>
class SimJointBus : public JointBus<N> {
public:
    using Joints = std::array<double, N>;
    explicit SimJointBus(const SimBusParams<N>& p) : p_(p), q_(p.initial), target_(p.initial) {}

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

    bool write(const Joints& q, double gripper) override
    {
        std::this_thread::sleep_for(std::chrono::microseconds(p_.write_us));
        target_ = q;
        gripper_ = gripper;
        return true;
    }

    const Joints& actual() const { return q_; }
    double gripper() const { return gripper_; }

private:
    void step_()
    {
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        const double max_d = p_.joint_speed * dt;
        for (std::size_t i = 0; i < N; ++i) {
            const double d = target_[i] - q_[i];
            q_[i] += std::clamp(d, -max_d, max_d);
        }
    }

    SimBusParams<N> p_;
    Joints q_, target_;
    double gripper_ = 0.0;
    std::chrono::steady_clock::time_point last_{};
    std::mt19937 rng_{0};
};

// --------------------------------------------------------------------------
// HAL 본체
// --------------------------------------------------------------------------
struct ArmHalParams {
    Vec3 base_in_world{0.0, 0.0, 0.0};  // 로봇 base 가 월드에서 어디에 있는지

    // 기동 시 준비 자세: 그리기 자세(단위 쿼터니언) + ready_yaw 로 TCP 가 이 점에 선다. 제어 계층은 여기서 출발한다.
    //   접힌 자세나 툴이 기운 자세에서 바로 시작하면 (1) 관절 한계 밖이라 FAULT 이거나
    //   (2) 첫 IK 가 손목을 한 번에 크게 꺾는다. 그래서 제어 루프를 붙이기 전에 관절 공간에서 천천히 옮긴다.
    bool move_to_ready = true;
    Vec3 ready_point{0.20, 0.0, -0.04};
    double ready_yaw = 0.0;
    double ready_joint_speed = 0.5;   // [rad/s] 준비 자세로 갈 때 관절 속도
    double ready_tol = 0.02;          // [rad] 도착 판정
    double ready_timeout_s = 15.0;

    // 관절 공간 마지막 안전망 (HAL_INTERFACE.md §6). 선언한 EE 한계로는 정상 운전에서 닿지 않을 만큼 넉넉하게.
    // 걸리면 IK 가지가 바뀐 것 같은 이상이므로 그만큼만 움직이고 ok=false 로 알린다.
    double max_joint_speed = 2.0;     // [rad/s]

    // 그리퍼 = 3D 펜 방아쇠. eef=1 이면 쥔다(토출), 0 이면 편다. 단위는 버스와 같다.
    double gripper_open = 0.0;
    double gripper_closed = 0.0;
};

// Robot 이 제공해야 하는 것 (so_arm_hal.hpp 의 SoArmRobot 참고)
//   static constexpr std::size_t N;  using Joints = std::array<double, N>;
//   static halkin::Frame fk(const Joints&);
//   static double lo(std::size_t), hi(std::size_t);          // IK 가 쓰는 관절 범위 (여유 포함)
//   struct Ik { Joints q; bool ok; const char* note; };
//   static Ik solve(const Vec3& p_base, const std::array<double, 4>& quat_base, const Joints& seed, const halkin::IkConfig&);
//   static Joints ready_seed();                              // 준비 자세 IK 시작값
template <typename Robot>
class ArmHal : public ctl::ThreadedHal {
public:
    static constexpr std::size_t N = Robot::N;
    using Joints = typename Robot::Joints;

    ArmHal(const ctl::RobotCapabilities& caps, JointBus<N>& bus, const ArmHalParams& p)
        : ctl::ThreadedHal(caps), bus_(bus), p_(p)
    {
    }

    // 마지막 IK 결과 (디버그/시연용)
    const typename Robot::Ik& last_ik() const { return last_ik_; }
    // 준비 자세 관절값 (connect 뒤에 의미가 있다)
    const Joints& ready_joints() const { return q_ready_; }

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
        if (p_.move_to_ready && !move_to_ready_(err)) return false;
        last_write_ = std::chrono::steady_clock::now();
        return true;
    }

    // ---- TODO 2: 상태 읽기 ----
    bool poll_once(ctl::RobotState& out) override
    {
        std::int64_t t_ns = 0;
        if (!bus_.read(q_now_, t_ns)) return false;

        const halkin::Frame f = Robot::fk(q_now_);
        const auto quat = halkin::quat_from_matrix(f.R);
        const Vec3& b = p_.base_in_world;
        out.t_ns = t_ns;                       // 버스에서 실제로 읽은 시각
        out.pose.p = {f.p[0] + b[0], f.p[1] + b[1], f.p[2] + b[2]};  // base -> world
        out.pose.q = {quat[0], quat[1], quat[2], quat[3]};
        out.wrench = ctl::Vec6{};              // 힘 센서 없음 (caps.supports_force = false)
        out.ok = true;

        // 관절 공간 보호는 HAL 몫이다 (CPP_FAST_PATH.md §9 결정 2)
        for (std::size_t i = 0; i < N; ++i) {
            if (q_now_[i] <= Robot::lo(i) - 0.02 || q_now_[i] >= Robot::hi(i) + 0.02) {
                out.ok = false;
                out.set_note("joint_out_of_range");
            }
        }
        // 로봇이 스스로 알린 이상 (서보 에러, 비상정지, 통신 이상)
        if (const char* f_note = bus_.fault()) {
            out.ok = false;
            out.set_note(f_note);
        }
        // IK 실패 같은 쓰기 이상은 ThreadedHal 이 다음 성공까지 붙잡아 ok=false 로 싣는다.
        return true;
    }

    // ---- TODO 3: 명령 쓰기 ----
    bool write_once(const ctl::Pose& target, int eef) override
    {
        const Vec3& b = p_.base_in_world;
        const Vec3 p_base{target.p[0] - b[0], target.p[1] - b[1], target.p[2] - b[2]};
        const double gripper = eef ? p_.gripper_closed : p_.gripper_open;

        last_ik_ = Robot::solve(p_base, {target.q[0], target.q[1], target.q[2], target.q[3]}, q_cmd_,
                                halkin::IkConfig{});  // 시작값 = 직전 해
        if (!last_ik_.ok) {
            // 조용히 넘기지 않는다 -> 제어 계층이 FAULT 로 멈춘다. 팔은 마지막 정상 목표에 그대로 둔다.
            report_write_error(last_ik_.note);
            bus_.write(q_cmd_, p_.gripper_open);
            return false;
        }

        // 관절 스텝 제한: 실제로 흐른 시간만큼만 움직인다 (버스가 밀려도 dt 를 과하게 잡지 않는다)
        const auto now = std::chrono::steady_clock::now();
        const double period_s = static_cast<double>(caps_.control_period_ns) * 1e-9;
        double dt = std::chrono::duration<double>(now - last_write_).count();
        dt = std::clamp(dt, period_s, 5.0 * period_s);
        const double max_step = p_.max_joint_speed * dt;
        double worst = 0.0;
        for (std::size_t i = 0; i < N; ++i) worst = std::max(worst, std::fabs(last_ik_.q[i] - q_cmd_[i]));
        Joints q = last_ik_.q;
        const bool limited = worst > max_step;
        if (limited) {
            const double k = max_step / worst;  // 방향은 유지하고 크기만 줄인다
            for (std::size_t i = 0; i < N; ++i) q[i] = q_cmd_[i] + (last_ik_.q[i] - q_cmd_[i]) * k;
        }

        q_cmd_ = q;
        last_write_ = now;
        if (!bus_.write(q_cmd_, limited ? p_.gripper_open : gripper)) {
            report_write_error("bus_write_failed");
            return false;
        }
        if (limited) {
            report_write_error("joint_step_limit");
            return false;
        }
        return true;
    }

private:
    // 관절 공간 직선으로 준비 자세까지 천천히 옮긴다 (비RT, 제어 루프 시작 전).
    bool move_to_ready_(std::string& err)
    {
        // 준비 자세 해는 그리기 자세로 잘 수렴하는 기준 자세에서 구한다 (현재 자세는 접혀 있을 수 있다)
        halkin::IkConfig cfg;
        cfg.max_iter = 400;
        const Vec3& b = p_.base_in_world;
        const Vec3 pr{p_.ready_point[0] - b[0], p_.ready_point[1] - b[1], p_.ready_point[2] - b[2]};
        const std::array<double, 4> qr{0.0, 0.0, std::sin(p_.ready_yaw * 0.5), std::cos(p_.ready_yaw * 0.5)};
        const typename Robot::Ik r = Robot::solve(pr, qr, Robot::ready_seed(), cfg);
        if (!r.ok) {
            err = std::string("준비 자세 IK 실패: ") + r.note;
            return false;
        }
        q_ready_ = r.q;

        const Joints q0 = q_now_;
        double dist = 0.0;
        for (std::size_t i = 0; i < N; ++i) dist = std::max(dist, std::fabs(q_ready_[i] - q0[i]));
        const double duration = std::max(dist / p_.ready_joint_speed, 0.05);
        const auto period = std::chrono::nanoseconds(caps_.control_period_ns > 0 ? caps_.control_period_ns : 2'000'000);
        const auto t0 = std::chrono::steady_clock::now();
        auto next = t0;
        std::int64_t t_ns = 0;
        while (true) {
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double s = std::min(t / duration, 1.0);
            const double a = s * s * (3.0 - 2.0 * s);  // 출발·도착에서 속도 0
            Joints q;
            for (std::size_t i = 0; i < N; ++i) q[i] = q0[i] + (q_ready_[i] - q0[i]) * a;
            if (!bus_.write(q, p_.gripper_open)) {
                err = "준비 자세 이동 중 쓰기 실패";
                return false;
            }
            if (!bus_.read(q_now_, t_ns)) {
                err = "준비 자세 이동 중 읽기 실패";
                return false;
            }
            if (const char* f_note = bus_.fault()) {
                err = std::string("준비 자세 이동 중 로봇 이상: ") + f_note;
                return false;
            }
            if (s >= 1.0) {
                double e = 0.0;
                for (std::size_t i = 0; i < N; ++i) e = std::max(e, std::fabs(q_now_[i] - q_ready_[i]));
                if (e < p_.ready_tol) break;
            }
            if (t > duration + p_.ready_timeout_s) {
                err = "준비 자세에 도착하지 못함 (서보가 따라오지 않음)";
                return false;
            }
            next += period;
            std::this_thread::sleep_until(next);
        }
        q_cmd_ = q_ready_;
        return true;
    }

    JointBus<N>& bus_;
    ArmHalParams p_;
    Joints q_now_{};   // 마지막으로 읽은 실제 관절값
    Joints q_cmd_{};   // 마지막으로 보낸 관절 목표 (= 다음 IK 의 시작값)
    Joints q_ready_{};
    typename Robot::Ik last_ik_{};
    std::chrono::steady_clock::time_point last_write_{};
};

}  // namespace halarm
