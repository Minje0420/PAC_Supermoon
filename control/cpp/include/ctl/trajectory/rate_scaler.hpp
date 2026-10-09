// 재생 속도 스케일러 (버퍼가 마르면 시간축을 늘려 감속). control_layer/trajectory/rate_scaler.py 포팅.
//
//   s = clip(remaining / t_low, 0, 1),   play_t += s * dt
// 경로 모양은 그대로 두고 속도만 줄인다.
#pragma once

#include <algorithm>

namespace ctl {

class RateScaler {
public:
    explicit RateScaler(double t_low_s = 0.15, double ramp_up_s = 0.20, double ramp_down_s = 0.10,
                        double t_exhausted_s = 0.005) noexcept
        : t_low_s(t_low_s), ramp_up_s(ramp_up_s), ramp_down_s(ramp_down_s), t_exhausted_s(t_exhausted_s)
    {
    }

    void reset(double r = 0.0) noexcept { rate = r; }

    // freeze=true 면 목표 배율을 0 으로 (HOLDING/FAULT)
    double update(double remaining_s, double dt_s, bool freeze = false) noexcept
    {
        double target;
        if (freeze || remaining_s <= t_exhausted_s) {
            target = 0.0;
        } else {
            target = std::clamp(remaining_s / std::max(t_low_s, 1e-6), 0.0, 1.0);
        }
        if (target > rate) {
            rate = std::min(target, rate + dt_s / std::max(ramp_up_s, 1e-6));
        } else {
            rate = std::max(target, rate - dt_s / std::max(ramp_down_s, 1e-6));
        }
        rate = std::clamp(rate, 0.0, 1.0);
        return rate;
    }

    double t_low_s;
    double ramp_up_s;
    double ramp_down_s;
    // 이 값보다 적게 남으면 소진된 것으로 보고 목표 배율을 0 으로 끊는다
    double t_exhausted_s;
    double rate = 0.0;
};

}  // namespace ctl
