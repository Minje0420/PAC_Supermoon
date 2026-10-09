// 제어 계층 상태기계. control_layer/state/mode.py 포팅.
//
//   TRACKING  정상 재생
//   DRAINING  남은 궤적이 곧 소진 -> 시간축을 늘려 감속 (실제 감속은 RateScaler)
//   HOLDING   정지. 마지막 명령 pose 유지. EEF 는 safe 값(펌프 OFF)
//   FAULT     HOLD 가 너무 오래 지속되거나 HAL 이상 -> 수동 재개를 기다린다
//
// DRAINING / HOLDING / FAULT 로 들어갈 때마다 epoch 을 올린다 (AI 에게 준 약속이 깨졌다는 표시).
#pragma once

#include <cstdint>

namespace ctl {

enum class ControlMode : std::uint8_t { Idle = 0, Tracking = 1, Draining = 2, Holding = 3, Fault = 4 };

struct ModeParams {
    double t_low_s = 0.15;          // 남은 재생 시간이 이보다 적으면 DRAINING
    double t_hold_timeout_s = 2.0;  // HOLDING 이 이보다 길어지면 FAULT
    double resume_rate = 0.05;      // 재생 배율이 이 값을 넘으면 TRACKING 복귀로 본다
    double t_exhausted_s = 0.005;   // 남은 재생 시간이 이보다 적으면 소진
};

class ModeMachine {
public:
    explicit ModeMachine(const ModeParams& params = {}) noexcept : p(params) {}

    void force_fault(std::int64_t now_ns) noexcept { enter(ControlMode::Fault, now_ns); }

    void clear_fault(std::int64_t now_ns) noexcept
    {
        if (mode == ControlMode::Fault) enter(ControlMode::Idle, now_ns);
    }

    ControlMode update(std::int64_t now_ns, bool has_track, double remaining_s, double rate) noexcept
    {
        if (mode == ControlMode::Fault) return mode;  // 수동 해제 전까지 유지

        if (!has_track) {
            if (mode == ControlMode::Idle || mode == ControlMode::Holding) {
                check_hold_timeout(now_ns);
                return mode;
            }
            enter(ControlMode::Holding, now_ns);
            return mode;
        }

        if (remaining_s <= p.t_exhausted_s && rate <= p.resume_rate) {
            enter(ControlMode::Holding, now_ns);
            check_hold_timeout(now_ns);
        } else if (remaining_s < p.t_low_s) {
            enter(ControlMode::Draining, now_ns);
        } else {
            enter(ControlMode::Tracking, now_ns);
        }
        return mode;
    }

    bool is_moving() const noexcept { return mode == ControlMode::Tracking || mode == ControlMode::Draining; }
    // 재생을 멈춰야 하는 상태
    bool frozen() const noexcept { return mode == ControlMode::Holding || mode == ControlMode::Fault; }

    ModeParams p;
    ControlMode mode = ControlMode::Idle;
    std::uint32_t epoch = 0;
    std::int64_t t_mode_enter_ns = 0;

private:
    void enter(ControlMode m, std::int64_t now_ns) noexcept
    {
        if (m == mode) return;
        mode = m;
        t_mode_enter_ns = now_ns;
        if (m == ControlMode::Draining || m == ControlMode::Holding || m == ControlMode::Fault) ++epoch;
    }

    void check_hold_timeout(std::int64_t now_ns) noexcept
    {
        if (mode != ControlMode::Holding) return;
        if (static_cast<double>(now_ns - t_mode_enter_ns) * 1e-9 > p.t_hold_timeout_s) enter(ControlMode::Fault, now_ns);
    }
};

}  // namespace ctl
