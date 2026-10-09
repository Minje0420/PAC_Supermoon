#include "ctl/trajectory/blender.hpp"

#include <algorithm>

namespace ctl {

namespace {
Vec3 clamp_norm(const Vec3& v, double limit)
{
    if (limit <= 0.0) return v;
    const double n = norm(v);
    if (n > limit) return v * (limit / n);
    return v;
}
}  // namespace

void OffsetBlender::reseed(const Pose& cmd_pose, const Vec3& cmd_lin_vel, const Vec3& cmd_ang_vel,
                           const TrackSample& target) noexcept
{
    if (mode == BlendMode::Hard) {
        reset();
        return;
    }
    const PoseDelta d = pose_minus(cmd_pose, target.pose);
    state.e_p = d.dp;
    state.e_w = d.dw;
    if (mode == BlendMode::Shift) {
        // 오프셋을 그대로 유지 (속도항 불필요)
        state.de_p = zeros3();
        state.de_w = zeros3();
    } else {
        state.de_p = cmd_lin_vel - target.lin_vel;
        state.de_w = cmd_ang_vel - target.ang_vel;
    }
}

void OffsetBlender::step(double dt_s) noexcept
{
    if (mode == BlendMode::Shift || mode == BlendMode::Hard) return;
    const double w = 1.0 / std::max(tau_s, 1e-4);
    BlendState& s = state;
    // 임계감쇠 2차 시스템, semi-implicit Euler
    const Vec3 acc_p = -2.0 * w * s.de_p - (w * w) * s.e_p;
    const Vec3 acc_w = -2.0 * w * s.de_w - (w * w) * s.e_w;
    s.de_p = clamp_norm(s.de_p + acc_p * dt_s, max_corr_speed);
    s.de_w = clamp_norm(s.de_w + acc_w * dt_s, max_corr_ang_speed);
    s.e_p = s.e_p + s.de_p * dt_s;
    s.e_w = s.e_w + s.de_w * dt_s;
}

}  // namespace ctl
