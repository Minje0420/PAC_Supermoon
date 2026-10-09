// 청크 전환 보간 (오프셋 동역학). control_layer/trajectory/blender.py 포팅.
//
//   cmd(t) = T(t) ⊕ e(t),   ë = -2ω·ė - ω²·e   (임계감쇠, ω = 1/tau)
//   e(0) = cmd_prev ⊖ T(0),  ė(0) = v_cmd_prev - v_T(0)   -> 전환 순간 C1 연속
//
// 원리 설명은 Python 파일 docstring 참고. predict_offset(약속 궤적용)은 느린 경로에 남는다.
#pragma once

#include "ctl/geometry/se3.hpp"
#include "ctl/trajectory/track.hpp"

namespace ctl {

struct BlendState {
    Vec3 e_p{};   // 위치 오프셋 [m]
    Vec3 de_p{};  // 위치 오프셋 속도 [m/s]
    Vec3 e_w{};   // 회전 오프셋 (회전 벡터) [rad]
    Vec3 de_w{};  // 회전 오프셋 속도 [rad/s]
};

class OffsetBlender {
public:
    OffsetBlender(double tau_s = 0.15, BlendMode mode = BlendMode::OffsetDecay, double max_corr_speed = 0.25,
                  double max_corr_ang_speed = 1.5) noexcept
        : tau_s(tau_s), mode(mode), max_corr_speed(max_corr_speed), max_corr_ang_speed(max_corr_ang_speed)
    {
    }

    void reset() noexcept { state = BlendState{}; }

    // 새 궤적으로 전환할 때. 현재 명령 상태와 새 궤적의 차이를 오프셋으로 흡수한다.
    void reseed(const Pose& cmd_pose, const Vec3& cmd_lin_vel, const Vec3& cmd_ang_vel,
                const TrackSample& target) noexcept;

    // 1 kHz 마다. 오프셋을 0 으로 수렴시킨다.
    void step(double dt_s) noexcept;

    Pose apply(const Pose& target_pose) const noexcept { return apply_delta_world(target_pose, state.e_p, state.e_w); }

    // 오프셋까지 반영한 명령 속도 (다음 전환의 ė(0) 로 쓰인다)
    void apply_vel(const TrackSample& target, Vec3& lin, Vec3& ang) const noexcept
    {
        lin = target.lin_vel + state.de_p;
        ang = target.ang_vel + state.de_w;
    }

    double offset_norm_p() const noexcept { return norm(state.e_p); }
    double offset_norm_w() const noexcept { return norm(state.e_w); }

    double tau_s;
    BlendMode mode;
    double max_corr_speed;      // 오프셋 보정이 더할 수 있는 최대 속도 [m/s]
    double max_corr_ang_speed;  // [rad/s]
    BlendState state;
};

}  // namespace ctl
