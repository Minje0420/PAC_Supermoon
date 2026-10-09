// 통신 HAL 계층과의 경계. control_layer/hal_client/base.py 대응.
//
// 제어 계층은 월드 좌표계 EEF pose + EEF 신호만 주고받는다. 관절도 DOF 도 모른다.
// HAL 은 빠른 경로와 **같은 RT 프로세스 안에서** 이 인터페이스로 붙는다 (docs/CPP_FAST_PATH.md §9).
// read_state / send_target 은 1 kHz 루프 안에서 직접 호출되므로 블로킹·할당·예외 금지.
// 로봇 I/O 는 HAL 내부 스레드에서 한다 → threaded_hal.hpp 를 상속하면 그 구조가 이미 들어 있다.
// 규약 전체는 docs/HAL_INTERFACE.md.
#pragma once

#include "ctl/compliance/admittance.hpp"
#include "ctl/geometry/se3.hpp"

#include <cstdint>
#include <cstring>

namespace ctl {

struct RobotState {
    std::int64_t t_ns = 0;  // 측정 시각 (명령 시각이 아님), CLOCK_MONOTONIC. 버스에서 실제로 읽은 시각
    Pose pose;              // 월드 좌표계 EEF pose
    Vec6 wrench{};          // 추정 외력, 없으면 0
    bool ok = true;         // false 면 제어 계층이 FAULT 로 간다 (연속 N 회)
    char note[48]{};        // 이상 사유 (고정 크기: RT 경로에서 할당하지 않기 위해)

    void set_note(const char* s) noexcept
    {
        std::strncpy(note, s, sizeof(note) - 1);
        note[sizeof(note) - 1] = '\0';
    }
};

// 로봇이 맞출 수 있는 자세 자유도
enum class Orientation : std::uint8_t {
    Full = 0,          // 6D 전부
    YawOnly = 1,       // 툴 축을 수직으로 고정, 수직축 회전(yaw)만 (5축 + 도포 작업)
    PositionOnly = 2,  // 자세는 맞추지 않는다
};

// 로봇 사양. 기동 시 한 번 읽어 설정에 반영한다 (더 보수적인 쪽).
// 값의 원본은 config/robot/<이름>.json. 필드 의미는 HAL_INTERFACE.md §5.
struct RobotCapabilities {
    char name[32] = "unknown";
    int dof = 0;
    bool supports_force = false;
    Orientation orientation = Orientation::Full;
    double v_max = 0.30;      // [m/s]
    double a_max = 3.0;       // [m/s^2]
    double w_max = 2.0;       // [rad/s]
    double alpha_max = 20.0;  // [rad/s^2]
    Vec3 workspace_min{-1.0, -1.0, -0.2};
    Vec3 workspace_max{1.0, 1.0, 1.0};
    std::int64_t control_period_ns = 1'000'000;  // HAL 이 감당할 수 있는 최소 주기
};

class HalClient {
public:
    virtual ~HalClient() = default;

    // 기동 시 1 회. 구현하지 않으면 보수적인 기본값.
    virtual RobotCapabilities capabilities() const { return RobotCapabilities{}; }

    // 매 틱. 최신 측정값을 돌려준다 (블로킹 금지).
    virtual RobotState read_state(std::int64_t now_ns) noexcept = 0;

    // 매 틱. 월드 절대 목표 pose + 0/1 (블로킹 금지).
    virtual void send_target(std::int64_t now_ns, const Pose& pose, int eef) noexcept = 0;
};

}  // namespace ctl
