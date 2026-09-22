// 노이즈 필터링 (One Euro Filter). control_layer/signal/one_euro.py 포팅.
//
// 느리게 움직일 때는 강하게, 빠르게 움직일 때는 약하게 거른다.
// 자세는 직전 출력 대비 증분 회전 벡터를 필터링한 뒤 다시 곱한다.
#pragma once

#include "ctl/geometry/se3.hpp"

#include <algorithm>
#include <cmath>

namespace ctl {

inline double one_euro_alpha(double cutoff, double dt)
{
    const double tau = 1.0 / (2.0 * M_PI * std::max(cutoff, 1e-6));
    return 1.0 / (1.0 + tau / std::max(dt, 1e-9));
}

class OneEuroVec3 {
public:
    OneEuroVec3(double min_cutoff = 1.0, double beta = 0.05, double d_cutoff = 1.0) noexcept
        : min_cutoff(min_cutoff), beta(beta), d_cutoff(d_cutoff)
    {
    }

    void reset() noexcept
    {
        has_prev_ = false;
        dx_prev_ = zeros3();
    }
    void reset(const Vec3& x) noexcept
    {
        has_prev_ = true;
        x_prev_ = x;
        dx_prev_ = zeros3();
    }

    Vec3 filter(const Vec3& x, double dt) noexcept
    {
        if (!has_prev_) {
            has_prev_ = true;
            x_prev_ = x;
            return x;
        }
        const Vec3 dx = (x - x_prev_) / std::max(dt, 1e-9);
        const double a_d = one_euro_alpha(d_cutoff, dt);
        const Vec3 dx_hat = a_d * dx + (1 - a_d) * dx_prev_;
        const double cutoff = min_cutoff + beta * norm(dx_hat);
        const double a = one_euro_alpha(cutoff, dt);
        const Vec3 x_hat = a * x + (1 - a) * x_prev_;
        x_prev_ = x_hat;
        dx_prev_ = dx_hat;
        return x_hat;
    }

    double min_cutoff;
    double beta;
    double d_cutoff;

private:
    bool has_prev_ = false;
    Vec3 x_prev_{};
    Vec3 dx_prev_{};
};

class PoseOneEuro {
public:
    // 1 kHz 명령 경로에 놓이므로 cutoff 를 낮게 잡으면 그만큼 지연이 생긴다. 기본 8 Hz (~20 ms).
    PoseOneEuro(double min_cutoff_pos = 8.0, double beta_pos = 0.03, double min_cutoff_rot = 8.0,
                double beta_rot = 0.03) noexcept
        : pos(min_cutoff_pos, beta_pos), rot(min_cutoff_rot, beta_rot)
    {
    }

    void reset(const Pose& pose) noexcept
    {
        pos.reset(pose.p);
        rot.reset();
        has_q_ = true;
        q_prev_ = quat_normalize(pose.q);
    }

    Pose filter(const Pose& pose, double dt) noexcept
    {
        const Vec3 p = pos.filter(pose.p, dt);
        if (!has_q_) {
            has_q_ = true;
            q_prev_ = quat_normalize(pose.q);
            return {p, q_prev_};
        }
        // 직전 출력 대비 증분 회전을 필터링
        const Vec3 dw = log_so3(quat_mul(pose.q, quat_conj(q_prev_)));
        const Vec3 dw_hat = rot.filter(dw, dt);
        const Quat q = quat_normalize(quat_mul(exp_so3(dw_hat), q_prev_));
        q_prev_ = q;
        return {p, q};
    }

    // 지터가 크면 더 강하게 거른다 (cutoff 를 낮춘다). 하한은 지연을 고려해 둔다.
    void set_jitter(double jitter_ms, double base_cutoff = 8.0) noexcept
    {
        const double scale = std::clamp(1.0 - jitter_ms / 100.0, 0.5, 1.0);
        pos.min_cutoff = base_cutoff * scale;
        rot.min_cutoff = base_cutoff * scale;
    }

    OneEuroVec3 pos;
    OneEuroVec3 rot;

private:
    bool has_q_ = false;
    Quat q_prev_{0.0, 0.0, 0.0, 1.0};
};

}  // namespace ctl
