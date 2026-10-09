// Admittance 보정. control_layer/compliance/admittance.py 포팅.
//
//   M * e_ddot + D * e_dot + K * e = F_ext   (축별 대각),   cmd = target ⊕ e
// 힘 추정이 없는 로봇이면 enabled=false 로 그대로 통과한다.
#pragma once

#include "ctl/geometry/se3.hpp"

#include <array>
#include <cmath>

namespace ctl {

using Vec6 = std::array<double, 6>;

struct AdmittanceParams {
    bool enabled = false;
    Vec6 M{2.0, 2.0, 2.0, 0.05, 0.05, 0.05};
    Vec6 D{60.0, 60.0, 60.0, 2.0, 2.0, 2.0};
    Vec6 K{300.0, 300.0, 300.0, 10.0, 10.0, 10.0};
    Vec6 deadband{1.0, 1.0, 1.0, 0.05, 0.05, 0.05};
    double max_offset_p = 0.01;  // [m]
    double max_offset_w = 0.1;   // [rad]
};

class Admittance {
public:
    explicit Admittance(const AdmittanceParams& params = {}) noexcept : p(params) {}

    void reset() noexcept
    {
        e = {};
        de = {};
    }

    // wrench = [fx, fy, fz, tx, ty, tz] (월드 기준)
    Pose apply(const Pose& target, const Vec6& wrench, double dt) noexcept
    {
        if (!p.enabled) return target;
        step(wrench, dt);
        return apply_delta_world(target, {e[0], e[1], e[2]}, {e[3], e[4], e[5]});
    }

    double offset_norm_p() const noexcept { return std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]); }

    AdmittanceParams p;
    Vec6 e{};
    Vec6 de{};

private:
    void step(const Vec6& wrench, double dt) noexcept
    {
        for (int i = 0; i < 6; ++i) {
            // deadband: 추정 노이즈를 죽인다
            const double sgn = (wrench[i] > 0.0) - (wrench[i] < 0.0);
            const double f = sgn * std::fmax(std::fabs(wrench[i]) - p.deadband[i], 0.0);
            const double acc = (f - p.D[i] * de[i] - p.K[i] * e[i]) / p.M[i];
            de[i] = de[i] + acc * dt;
            e[i] = e[i] + de[i] * dt;
        }
        // 오프셋 상한
        const double np_ = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
        if (np_ > p.max_offset_p) {
            for (int i = 0; i < 3; ++i) {
                e[i] *= p.max_offset_p / np_;
                de[i] *= 0.5;
            }
        }
        const double nw = std::sqrt(e[3] * e[3] + e[4] * e[4] + e[5] * e[5]);
        if (nw > p.max_offset_w) {
            for (int i = 3; i < 6; ++i) {
                e[i] *= p.max_offset_w / nw;
                de[i] *= 0.5;
            }
        }
    }
};

}  // namespace ctl
