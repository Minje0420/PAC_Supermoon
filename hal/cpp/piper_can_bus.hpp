// AgileX Piper CAN 버스 (SocketCAN). halarm::JointBus<6> 구현.
//
// 프로토콜 출처: agilexrobotics/piper_sdk (protocol_v2, piper_interface_v2.py). 모든 정수는 **빅엔디언**.
//   명령
//     0x151  제어 모드   [ctrl_mode=0x01 CAN, move_mode=0x01 MOVE J, 속도 %, mit=0x00 위치속도, 0, 설치위치 0x00, 0, 0]
//     0x155  J1, J2      int32 x2, 단위 0.001 도
//     0x156  J3, J4
//     0x157  J5, J6
//     0x159  그리퍼      int32 폭 0.001 mm (0~70 mm), uint16 힘 0.001 N·m, uint8 0x01 활성, uint8 0x00
//     0x471  모터 활성   [7 = 전체, 0x02 = 활성, 0...]
//   피드백
//     0x2A1  상태        [ctrl_mode, arm_status(0=정상), mode, teach, motion, traj, err_code uint16]
//     0x2A5~7 관절 각도  int32 x2, 0.001 도
//     0x2A8  그리퍼      int32 폭 0.001 mm, int16 힘, uint8 상태
//     0x261~6 모터 저속  [전압 u16, 드라이버 온도 i16, 모터 온도 i8, foc 상태 u8, 버스 전류 u16]
//                         foc 상태 bit0 저전압, 1 모터 과열, 2 과전류, 3 드라이버 과열, 4 충돌, 5 드라이버 에러, 6 활성, 7 구속
//
// 주의
//   - close() 에서 모터를 끄지 않는다. Piper 는 끄면 팔이 떨어진다. 끄려면 받친 상태에서 piper_sdk 로 직접 한다.
//   - 실기 미검증. 처음에는 build/piper_can_probe (piper_can_probe.cpp) 로 피드백만 읽어 각도·부호가 맞는지 먼저 확인한다.
#pragma once

#include "arm_hal.hpp"
#include "piper_kinematics.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

namespace piper {

// --------------------------------------------------------------------------
// 프레임 인코딩 (하드웨어 없이 테스트할 수 있게 따로 둔다)
// --------------------------------------------------------------------------
namespace can_proto {

inline constexpr std::uint32_t kMotionCtrl2 = 0x151;
inline constexpr std::uint32_t kJointCtrl12 = 0x155;
inline constexpr std::uint32_t kJointCtrl34 = 0x156;
inline constexpr std::uint32_t kJointCtrl56 = 0x157;
inline constexpr std::uint32_t kGripperCtrl = 0x159;
inline constexpr std::uint32_t kMotorEnable = 0x471;
inline constexpr std::uint32_t kStatusFb = 0x2A1;
inline constexpr std::uint32_t kJointFb12 = 0x2A5;
inline constexpr std::uint32_t kJointFb34 = 0x2A6;
inline constexpr std::uint32_t kJointFb56 = 0x2A7;
inline constexpr std::uint32_t kGripperFb = 0x2A8;
inline constexpr std::uint32_t kLowSpdFb1 = 0x261;  // ~0x266

inline constexpr double kRadToMilliDeg = 180.0 / M_PI * 1000.0;

struct Frame {
    std::uint32_t id = 0;
    std::uint8_t len = 8;
    std::uint8_t data[8]{};
};

inline void put_i32(std::uint8_t* d, std::int32_t v)
{
    const auto u = static_cast<std::uint32_t>(v);
    d[0] = static_cast<std::uint8_t>(u >> 24);
    d[1] = static_cast<std::uint8_t>(u >> 16);
    d[2] = static_cast<std::uint8_t>(u >> 8);
    d[3] = static_cast<std::uint8_t>(u);
}
inline void put_u16(std::uint8_t* d, std::uint16_t v)
{
    d[0] = static_cast<std::uint8_t>(v >> 8);
    d[1] = static_cast<std::uint8_t>(v);
}
inline std::int32_t get_i32(const std::uint8_t* d)
{
    return static_cast<std::int32_t>((std::uint32_t(d[0]) << 24) | (std::uint32_t(d[1]) << 16) |
                                     (std::uint32_t(d[2]) << 8) | std::uint32_t(d[3]));
}
inline std::uint16_t get_u16(const std::uint8_t* d) { return static_cast<std::uint16_t>((d[0] << 8) | d[1]); }

inline std::int32_t rad_to_mdeg(double rad) { return static_cast<std::int32_t>(std::lround(rad * kRadToMilliDeg)); }
inline double mdeg_to_rad(std::int32_t v) { return static_cast<double>(v) / kRadToMilliDeg; }

inline Frame motion_ctrl_move_j(std::uint8_t speed_percent)
{
    Frame f;
    f.id = kMotionCtrl2;
    f.data[0] = 0x01;  // CAN 명령 제어 모드
    f.data[1] = 0x01;  // MOVE J
    f.data[2] = speed_percent;
    f.data[3] = 0x00;  // 위치·속도 모드 (MIT 아님)
    return f;          // 나머지 0 (체류시간 0, 설치위치 0x00 = 바꾸지 않음)
}

inline Frame joint_ctrl(std::uint32_t id, double a_rad, double b_rad)
{
    Frame f;
    f.id = id;
    put_i32(f.data, rad_to_mdeg(a_rad));
    put_i32(f.data + 4, rad_to_mdeg(b_rad));
    return f;
}

inline Frame gripper_ctrl(double width_m, std::uint16_t effort_mNm, bool enable)
{
    Frame f;
    f.id = kGripperCtrl;
    put_i32(f.data, static_cast<std::int32_t>(std::lround(width_m * 1e6)));  // 0.001 mm
    put_u16(f.data + 4, effort_mNm);
    f.data[6] = enable ? 0x01 : 0x00;
    f.data[7] = 0x00;
    return f;
}

inline Frame motor_enable_all()
{
    Frame f;
    f.id = kMotorEnable;
    f.data[0] = 7;     // 전체 모터
    f.data[1] = 0x02;  // 활성
    return f;
}

}  // namespace can_proto

// --------------------------------------------------------------------------
// CAN 포트 — 실제 SocketCAN 또는 테스트용 가짜
// --------------------------------------------------------------------------
class CanPort {
public:
    virtual ~CanPort() = default;
    virtual bool open(std::string& err) = 0;
    virtual void close() {}
    virtual bool send(const can_proto::Frame& f) = 0;
    // 받을 프레임이 없으면 false (기다리지 않는다)
    virtual bool recv(can_proto::Frame& f) = 0;
};

class SocketCanPort : public CanPort {
public:
    explicit SocketCanPort(std::string ifname = "can0") : ifname_(std::move(ifname)) {}
    ~SocketCanPort() override { close(); }

    bool open(std::string& err) override
    {
        fd_ = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
        if (fd_ < 0) {
            err = "CAN 소켓 생성 실패";
            return false;
        }
        ifreq ifr{};
        std::strncpy(ifr.ifr_name, ifname_.c_str(), IFNAMSIZ - 1);
        if (::ioctl(fd_, SIOCGIFINDEX, &ifr) < 0) {
            err = "CAN 인터페이스 없음: " + ifname_ + " (piper_sdk 의 can_activate.sh 로 1 Mbps 로 올린다)";
            close();
            return false;
        }
        sockaddr_can addr{};
        addr.can_family = AF_CAN;
        addr.can_ifindex = ifr.ifr_ifindex;
        if (::bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            err = "CAN bind 실패: " + ifname_;
            close();
            return false;
        }
        ::fcntl(fd_, F_SETFL, ::fcntl(fd_, F_GETFL, 0) | O_NONBLOCK);
        return true;
    }

    void close() override
    {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }

    bool send(const can_proto::Frame& f) override
    {
        can_frame cf{};
        cf.can_id = f.id;
        cf.can_dlc = f.len;
        std::memcpy(cf.data, f.data, 8);
        return ::write(fd_, &cf, sizeof(cf)) == static_cast<ssize_t>(sizeof(cf));
    }

    bool recv(can_proto::Frame& f) override
    {
        can_frame cf{};
        if (::read(fd_, &cf, sizeof(cf)) != static_cast<ssize_t>(sizeof(cf))) return false;
        f.id = cf.can_id & CAN_SFF_MASK;
        f.len = cf.can_dlc;
        std::memcpy(f.data, cf.data, 8);
        return true;
    }

private:
    std::string ifname_;
    int fd_ = -1;
};

// --------------------------------------------------------------------------
// Piper 버스
// --------------------------------------------------------------------------
struct PiperCanParams {
    std::uint8_t move_speed_percent = 100;  // MOVE J 속도 %. 목표를 잘게 흘려보내므로 펌웨어 쪽에서 막지 않게 둔다
    std::uint16_t gripper_effort_mNm = 1000;  // 1 N·m (SDK 예제 값)
    double feedback_timeout_s = 1.0;   // 기동 시 첫 피드백 대기
    double enable_timeout_s = 5.0;     // 모터 활성 대기
    double stale_s = 0.05;             // 관절 피드백이 이만큼 안 오면 read() 실패
};

class PiperCanBus : public halarm::JointBus<kNumJoints> {
public:
    explicit PiperCanBus(CanPort& port, const PiperCanParams& p = PiperCanParams{}) : port_(port), p_(p) {}

    bool open(std::string& err) override
    {
        if (!port_.open(err)) return false;
        // 1) 피드백이 오는지 (CAN 속도·배선 확인)
        if (!wait_([this] { return have_all_joints_(); }, p_.feedback_timeout_s)) {
            err = "Piper 관절 피드백 없음 (전원, CAN 1 Mbps, 배선 확인)";
            return false;
        }
        // 2) 모터 활성. 활성 직후 팔이 움직이지 않도록 현재 각도를 목표로 먼저 보낸다
        if (!send_targets_(q_, gripper_fb_m_)) {
            err = "CAN 전송 실패";
            return false;
        }
        const bool enabled = wait_([this] {
            port_.send(can_proto::motor_enable_all());
            return all_enabled_();
        }, p_.enable_timeout_s);
        if (!enabled) {
            err = "Piper 모터 활성 실패 (비상정지 버튼, 전원 확인)";
            return false;
        }
        update_fault_();
        return true;
    }

    // 읽기 전용: 포트를 열고 피드백이 오는지만 본다. **아무 프레임도 보내지 않는다** (실기 첫 점검용).
    // 이후 read() 로 관절값·상태를 읽을 수 있다. write() 는 부르지 않는다.
    bool listen(std::string& err)
    {
        if (!port_.open(err)) return false;
        if (!wait_([this] { return have_all_joints_(); }, p_.feedback_timeout_s)) {
            err = "Piper 관절 피드백 없음 (전원, CAN 1 Mbps, 배선 확인)";
            return false;
        }
        return true;
    }

    // close() 에서 모터를 끄지 않는다 (끄면 팔이 떨어진다).
    void close() override { port_.close(); }

    bool read(Joints& q, std::int64_t& t_ns) override
    {
        drain_();
        const auto now = std::chrono::steady_clock::now();
        if (!have_all_joints_() || now - last_joint_rx_ > std::chrono::duration<double>(p_.stale_s)) return false;
        q = q_;
        t_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(last_joint_rx_.time_since_epoch()).count();
        update_fault_();
        return true;
    }

    bool write(const Joints& q, double gripper_m) override { return send_targets_(q, gripper_m); }

    const char* fault() const override { return fault_[0] != '\0' ? fault_ : nullptr; }

    double gripper_feedback_m() const { return gripper_fb_m_; }
    std::uint8_t arm_status() const { return arm_status_; }
    std::uint16_t err_code() const { return err_code_; }
    std::uint8_t foc_status(std::size_t motor) const { return foc_[motor]; }

private:
    template <typename F>
    bool wait_(F done, double timeout_s)
    {
        const auto t_end = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
        while (std::chrono::steady_clock::now() < t_end) {
            drain_();
            if (done()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        drain_();
        return done();
    }

    bool send_targets_(const Joints& q_in, double gripper_m)
    {
        using namespace can_proto;
        Joints q = q_in;
        for (std::size_t i = 0; i < kNumJoints; ++i) q[i] = std::fmin(std::fmax(q[i], kJointLo[i]), kJointHi[i]);
        const double g = std::fmin(std::fmax(gripper_m, 0.0), 0.07);
        // SDK 예제처럼 매 주기 제어 모드를 같이 보낸다 (CAN 제어 모드 유지)
        return port_.send(motion_ctrl_move_j(p_.move_speed_percent)) && port_.send(joint_ctrl(kJointCtrl12, q[0], q[1])) &&
               port_.send(joint_ctrl(kJointCtrl34, q[2], q[3])) && port_.send(joint_ctrl(kJointCtrl56, q[4], q[5])) &&
               port_.send(gripper_ctrl(g, p_.gripper_effort_mNm, true));
    }

    void drain_()
    {
        using namespace can_proto;
        Frame f;
        while (port_.recv(f)) {
            switch (f.id) {
                case kJointFb12:
                case kJointFb34:
                case kJointFb56: {
                    const std::size_t k = (f.id - kJointFb12) * 2;
                    q_[k] = mdeg_to_rad(get_i32(f.data));
                    q_[k + 1] = mdeg_to_rad(get_i32(f.data + 4));
                    seen_ |= 1u << (f.id - kJointFb12);
                    if (f.id == kJointFb56) last_joint_rx_ = std::chrono::steady_clock::now();  // 한 묶음의 끝
                    break;
                }
                case kStatusFb:
                    arm_status_ = f.data[1];
                    err_code_ = get_u16(f.data + 6);
                    break;
                case kGripperFb:
                    gripper_fb_m_ = static_cast<double>(get_i32(f.data)) * 1e-6;
                    break;
                default:
                    if (f.id >= kLowSpdFb1 && f.id < kLowSpdFb1 + kNumJoints) {
                        const std::size_t m = f.id - kLowSpdFb1;
                        foc_[m] = f.data[5];
                        foc_seen_ |= 1u << m;
                    }
                    break;
            }
        }
    }

    bool have_all_joints_() const { return seen_ == 0x7u; }
    bool all_enabled_() const
    {
        if (foc_seen_ != (1u << kNumJoints) - 1u) return false;
        for (std::size_t m = 0; m < kNumJoints; ++m)
            if (!(foc_[m] & (1u << 6))) return false;
        return true;
    }

    void update_fault_()
    {
        fault_[0] = '\0';
        if (arm_status_ == 0x01) {
            std::snprintf(fault_, sizeof(fault_), "piper_estop");
        } else if (arm_status_ != 0x00) {
            std::snprintf(fault_, sizeof(fault_), "piper_status_0x%02X", arm_status_);
        } else if (err_code_ != 0) {
            std::snprintf(fault_, sizeof(fault_), "piper_err_0x%04X", err_code_);
        } else {
            for (std::size_t m = 0; m < kNumJoints; ++m) {
                const std::uint8_t s = foc_[m];
                if (s & 0xBFu) {  // 활성 비트(6) 를 뺀 나머지는 전부 이상
                    std::snprintf(fault_, sizeof(fault_), "piper_motor%zu_0x%02X", m + 1, s);
                    break;
                }
                if ((foc_seen_ & (1u << m)) && !(s & (1u << 6))) {
                    std::snprintf(fault_, sizeof(fault_), "piper_motor%zu_disabled", m + 1);
                    break;
                }
            }
        }
    }

    CanPort& port_;
    PiperCanParams p_;
    Joints q_{};
    std::uint32_t seen_ = 0;       // 관절 피드백 3 프레임을 다 받았는가
    std::uint32_t foc_seen_ = 0;
    std::uint8_t foc_[kNumJoints]{};
    std::uint8_t arm_status_ = 0;
    std::uint16_t err_code_ = 0;
    double gripper_fb_m_ = 0.0;
    std::chrono::steady_clock::time_point last_joint_rx_{};
    char fault_[48] = "";
};

}  // namespace piper
