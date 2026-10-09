#include "ctl/trajectory/player.hpp"

#include <algorithm>
#include <cmath>

namespace ctl {

namespace {
constexpr double kNs = 1e-9;
}

void SequencePlayer::hold_pose(const Pose& pose, int eef) noexcept
{
    has_cmd_ = true;
    cmd_pose_ = pose;
    cmd_lin_ = zeros3();
    cmd_ang_ = zeros3();
    cmd_eef_ = eef;
}

void SequencePlayer::sync_cmd(const Pose& pose, const Vec3& lin_vel, const Vec3& ang_vel) noexcept
{
    has_cmd_ = true;
    cmd_pose_ = pose;
    cmd_lin_ = lin_vel;
    cmd_ang_ = ang_vel;
}

void SequencePlayer::schedule(const TrackPlan& plan) noexcept
{
    tracks_[1 - active_].assign(plan);
    pending_switch_ns_ = plan.switch_time_ns;
    has_pending_ = true;
}

void SequencePlayer::do_switch(std::int64_t now_ns) noexcept
{
    const int next = 1 - active_;
    const Track& track = tracks_[next];
    // 시간 정렬: 궤적의 로컬 시간을 벽시계에 맞춘다 -> 지나간 스텝은 자동으로 건너뛴다
    play_t_ns_ = std::max(now_ns, track.anchor_time_ns());
    const TrackSample sample = track.sample(play_t_ns_);
    if (has_cmd_) {
        blender_.reseed(cmd_pose_, cmd_lin_, cmd_ang_, sample);
    } else {
        blender_.reset();
    }
    active_ = next;
    has_track_ = true;
    ++n_switch_;
}

PlayOutput SequencePlayer::tick(std::int64_t now_ns, double dt_s, bool freeze) noexcept
{
    bool switched = false;
    if (has_pending_ && now_ns >= pending_switch_ns_) {
        has_pending_ = false;
        do_switch(now_ns);
        switched = true;
    }

    PlayOutput out;
    out.switched = switched;
    if (!has_track_) {
        rate_.update(0.0, dt_s, true);
        out.pose = has_cmd_ ? cmd_pose_ : Pose{};
        out.eef = cmd_eef_;
        return out;
    }

    const Track& track = tracks_[active_];
    const double remaining = track.remaining_s(play_t_ns_);
    const double rate = rate_.update(remaining, dt_s, freeze);
    // Python int(round(x)) 는 짝수 반올림이다. nearbyint(기본 FE_TONEAREST)가 같은 규칙.
    play_t_ns_ += static_cast<std::int64_t>(std::nearbyint(rate * dt_s / kNs));

    const TrackSample sample = track.sample(play_t_ns_);
    blender_.step(dt_s);
    const Pose pose = blender_.apply(sample.pose);
    Vec3 lin, ang;
    blender_.apply_vel(sample, lin, ang);
    // 재생 배율만큼 실제 속도도 느려진다
    lin = lin * rate;
    ang = ang * rate;

    cmd_pose_ = pose;
    cmd_lin_ = lin;
    cmd_ang_ = ang;
    cmd_eef_ = sample.eef;
    has_cmd_ = true;

    out.pose = pose;
    out.lin_vel = lin;
    out.ang_vel = ang;
    out.eef = sample.eef;
    out.rate = rate;
    out.remaining_s = track.remaining_s(play_t_ns_);
    out.has_track = true;
    return out;
}

}  // namespace ctl
