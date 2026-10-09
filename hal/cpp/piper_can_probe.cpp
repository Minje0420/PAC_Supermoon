// Piper 실기 첫 점검 — **읽기만 한다. 아무 명령도 보내지 않는다.**
//
//   ./build/piper_can_probe [can0] [초]
//
// 확인할 것
//   1) 관절 각도가 piper_sdk 의 piper_read_joint_state.py 와 같은가 (단위·부호)
//   2) 팔을 손으로 (전원 끈 채, 또는 활성 전) 움직이면 해당 관절만 바뀌는가
//   3) FK 로 계산한 TCP 가 실제 손가락 뿌리 위치와 맞는가 (줄자로 대략)
//   4) 상태(arm_status, err_code, 모터 foc) 가 정상인가
#include "piper_can_bus.hpp"

#include <cstdio>
#include <string>
#include <thread>

int main(int argc, char** argv)
{
    const std::string ifname = argc > 1 ? argv[1] : "can0";
    const double seconds = argc > 2 ? std::stod(argv[2]) : 10.0;
    piper::SocketCanPort port(ifname);
    piper::PiperCanBus bus(port);
    std::string err;
    if (!bus.listen(err)) {
        std::fprintf(stderr, "실패: %s\n", err.c_str());
        return 1;
    }
    std::printf("%s 에서 읽는 중 (%.0f 초, 명령은 보내지 않음)\n", ifname.c_str(), seconds);
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < t_end) {
        piper::Joints q{};
        std::int64_t t_ns = 0;
        if (!bus.read(q, t_ns)) {
            std::printf("피드백 끊김\n");
        } else {
            const halkin::Frame f = piper::forward_kinematics(q);
            std::printf("관절[도] %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f | TCP (%.3f, %.3f, %.3f) | 그리퍼 %.1f mm | "
                        "status 0x%02X err 0x%04X foc %02X %02X %02X %02X %02X %02X | %s\n",
                        q[0] * 180 / M_PI, q[1] * 180 / M_PI, q[2] * 180 / M_PI, q[3] * 180 / M_PI, q[4] * 180 / M_PI,
                        q[5] * 180 / M_PI, f.p[0], f.p[1], f.p[2], bus.gripper_feedback_m() * 1e3, bus.arm_status(),
                        bus.err_code(), bus.foc_status(0), bus.foc_status(1), bus.foc_status(2), bus.foc_status(3),
                        bus.foc_status(4), bus.foc_status(5), bus.fault() ? bus.fault() : "정상");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return 0;
}
