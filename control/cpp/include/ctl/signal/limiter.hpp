// 속도/가속도 리미터 (마지막 안전망). control_layer/signal/limits.py 포팅.
//
// 방향을 보존하도록 축별이 아니라 노름 기준으로 스케일한다.
//   v_des = (p_target - p_prev) / dt  -> |v| <= v_max
//   dv    = v_des - v_prev            -> |dv| <= a_max * dt
//   p     = p_prev + v * dt
#pragma once

#include "ctl/geometry/se3.hpp"

#include <algorithm>
#include <cstdint>

namespace ctl {

class PoseRateLimiter {
public:
    PoseRateLimiter(double v_max = 0.30, double a_max = 3.0, double w_max = 2.0, double alpha_max = 20.0) noexcept
        : v_max(v_max), a_max(a_max), w_max(w_max), alpha_max(alpha_max)
    {
    }

    void reset(const Pose& pose) noexcept
    {
        has_prev_ = true;
        p_prev_ = pose.p;
        q_prev_ = quat_normalize(pose.q);
        v_prev_ = zeros3();
        w_prev_ = zeros3();
    }

    Pose apply(const Pose& target, double dt) noexcept
    {
        if (!has_prev_) {
            reset(target);
            return target;
        }
        bool c1, c2, c3, c4;
        Vec3 v_des = clamp_norm((target.p - p_prev_) / std::max(dt, 1e-9), v_max, c1);
        const Vec3 dv = clamp_norm(v_des - v_prev_, a_max * dt, c2);
        const Vec3 v = v_prev_ + dv;
        const Vec3 p = p_prev_ + v * dt;

        Vec3 w_des = clamp_norm(log_so3(quat_mul(target.q, quat_conj(q_prev_))) / std::max(dt, 1e-9), w_max, c3);
        const Vec3 dw = clamp_norm(w_des - w_prev_, alpha_max * dt, c4);
        const Vec3 w = w_prev_ + dw;
        const Quat q = quat_normalize(quat_mul(exp_so3(w * dt), q_prev_));

        if (c1 || c2 || c3 || c4) ++n_clamped;

        p_prev_ = p;
        q_prev_ = q;
        v_prev_ = v;
        w_prev_ = w;
        return {p, q};
    }

    const Vec3& lin_velocity() const noexcept { return v_prev_; }
    const Vec3& ang_velocity() const noexcept { return w_prev_; }

    double v_max;      // m/s
    double a_max;      // m/s^2
    double w_max;      // rad/s
    double alpha_max;  // rad/s^2
    std::uint64_t n_clamped = 0;

private:
    static Vec3 clamp_norm(const Vec3& v, double limit, bool& clamped) noexcept
    {
        const double n = norm(v);
        clamped = limit > 0.0 && n > limit;
        return clamped ? v * (limit / n) : v;
    }

    bool has_prev_ = false;
    Vec3 p_prev_{};
    Quat q_prev_{0.0, 0.0, 0.0, 1.0};
    Vec3 v_prev_{};
    Vec3 w_prev_{};
};

}  // namespace ctl
