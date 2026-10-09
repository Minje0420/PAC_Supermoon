#include "ctl/trajectory/track.hpp"

#include <algorithm>
#include <cmath>

namespace ctl {

namespace {
constexpr double kNs = 1e-9;
}

void Track::assign(const TrackPlan& plan) noexcept
{
    plan_ = plan;
    if (plan_.n > kMaxSteps) plan_.n = kMaxSteps;
    dt_s_ = static_cast<double>(plan_.dt_ns) * kNs;
}

double Track::remaining_s(std::int64_t play_t_ns) const noexcept
{
    return std::max(0.0, static_cast<double>(end_time_ns() - play_t_ns) * kNs);
}

double Track::phase(std::int64_t play_t_ns) const noexcept
{
    return static_cast<double>(play_t_ns - plan_.anchor_time_ns) / static_cast<double>(plan_.dt_ns);
}

Vec3 Track::knot(int i) const noexcept
{
    const int j = std::clamp(i, 0, n());
    return {plan_.pos[j][0], plan_.pos[j][1], plan_.pos[j][2]};
}

Quat Track::quat(int i) const noexcept
{
    return {plan_.quat[i][0], plan_.quat[i][1], plan_.quat[i][2], plan_.quat[i][3]};
}

TrackSample Track::sample(std::int64_t play_t_ns) const noexcept
{
    const int nn = n();
    if (nn == 0) {
        return {Pose{knot(0), quat(0)}, zeros3(), zeros3(), plan_.eef[0]};
    }

    const double u = phase(play_t_ns);
    const double u_c = std::clamp(u, 0.0, static_cast<double>(nn));
    int k = static_cast<int>(std::floor(u_c));
    if (k >= nn) k = nn - 1;
    const double f = u_c - k;

    const Vec3 p0 = knot(k), p1 = knot(k + 1);
    const Vec3 pm1 = knot(k - 1), p2 = knot(k + 2);
    // Catmull-Rom tangent
    const Vec3 m0 = 0.5 * (p1 - pm1);
    const Vec3 m1 = 0.5 * (p2 - p0);
    const double f2 = f * f, f3 = f * f * f;
    const double h00 = 2 * f3 - 3 * f2 + 1;
    const double h10 = f3 - 2 * f2 + f;
    const double h01 = -2 * f3 + 3 * f2;
    const double h11 = f3 - f2;
    Vec3 p = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1;
    // 구간 파라미터 f 에 대한 미분 / dt = 속도
    const double dh00 = 6 * f2 - 6 * f;
    const double dh10 = 3 * f2 - 4 * f + 1;
    const double dh01 = -6 * f2 + 6 * f;
    const double dh11 = 3 * f2 - 2 * f;
    Vec3 v = (dh00 * p0 + dh10 * m0 + dh01 * p1 + dh11 * m1) / dt_s_;

    Quat q = slerp(quat(k), quat(k + 1), f);
    Vec3 w{plan_.ang[k][0], plan_.ang[k][1], plan_.ang[k][2]};

    // 궤적 끝을 넘어서면 정지 상태로 고정 (외삽 금지)
    if (u >= nn) {
        p = knot(nn);
        q = quat(nn);
        v = zeros3();
        w = zeros3();
    } else if (u <= 0.0) {
        p = knot(0);
        q = quat(0);
        v = zeros3();
        w = zeros3();
    }

    // 스텝 k 의 신호는 구간 (k, k+1] 동안 유효. 건너뛰어도 건너뛴 구간의 마지막 상태가 반영된다.
    const int eef_idx = std::clamp(static_cast<int>(std::ceil(u_c - 1e-9)), 0, nn);
    return {Pose{p, q}, v, w, plan_.eef[eef_idx]};
}

}  // namespace ctl
