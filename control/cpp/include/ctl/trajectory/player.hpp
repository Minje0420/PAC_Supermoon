// 시퀀스 재생. control_layer/trajectory/player.py 포팅 (predict 제외 — 느린 경로에 남는다).
//
//   1) 시간 정렬 : 새 궤적을 벽시계 시각에 맞춰 시작 (= 지나간 스텝 건너뛰기)
//   2) 전환 시점 : 예약된 switch_time 까지는 이전 궤적을 계속 재생
//   3) 재생      : play_t 를 재생 배율만큼 진행시키며 1 ms 목표를 뽑는다
//   4) 블렌딩    : OffsetBlender 로 전환 불연속을 흡수
//
// 시간축 두 개:  now_ns = 벽시계,  play_t_ns = 궤적 로컬 시간 (감속 재생 때문에 느리게 흐를 수 있다)
#pragma once

#include "ctl/trajectory/blender.hpp"
#include "ctl/trajectory/rate_scaler.hpp"
#include "ctl/trajectory/track.hpp"

#include <cstdint>

namespace ctl {

struct PlayOutput {
    Pose pose;          // 보정 전(블렌딩 포함) 목표 pose
    Vec3 lin_vel{};
    Vec3 ang_vel{};
    int eef = 0;
    double rate = 0.0;  // 현재 재생 배율
    double remaining_s = 0.0;
    bool has_track = false;
    bool switched = false;  // 이번 tick 에 궤적이 교체되었는가
};

class SequencePlayer {
public:
    SequencePlayer(OffsetBlender& blender, RateScaler& rate) noexcept : blender_(blender), rate_(rate) {}

    // 재생할 궤적이 없을 때의 기준 pose (기동 시 / 복귀 시)
    void hold_pose(const Pose& pose, int eef = 0) noexcept;

    // 하류 단계(리미터)를 거친 최종 명령을 되먹인다. 리미터가 잘랐을 때만 호출된다.
    void sync_cmd(const Pose& pose, const Vec3& lin_vel, const Vec3& ang_vel) noexcept;

    // 새 궤적 예약. 아직 전환하지 않은 예약은 덮어쓴다 (최신 우선).
    void schedule(const TrackPlan& plan) noexcept;
    void drop_pending() noexcept { has_pending_ = false; }
    void drop_track() noexcept { has_track_ = false; }

    PlayOutput tick(std::int64_t now_ns, double dt_s, bool freeze) noexcept;

    bool has_track() const noexcept { return has_track_; }
    bool has_pending() const noexcept { return has_pending_; }
    const Track& track() const noexcept { return tracks_[active_]; }
    std::int64_t play_t_ns() const noexcept { return play_t_ns_; }
    const Pose& cmd_pose() const noexcept { return cmd_pose_; }
    const Vec3& cmd_lin() const noexcept { return cmd_lin_; }
    const Vec3& cmd_ang() const noexcept { return cmd_ang_; }
    int cmd_eef() const noexcept { return cmd_eef_; }
    std::uint64_t n_switch() const noexcept { return n_switch_; }

private:
    void do_switch(std::int64_t now_ns) noexcept;

    OffsetBlender& blender_;
    RateScaler& rate_;

    // 궤적 슬롯 두 개: active_ 가 재생 중, 나머지가 예약. 전환은 인덱스만 바꾼다 (복사 없음).
    Track tracks_[2];
    int active_ = 0;
    bool has_track_ = false;
    bool has_pending_ = false;
    std::int64_t pending_switch_ns_ = 0;

    std::int64_t play_t_ns_ = 0;
    // 마지막으로 내보낸 명령 (전환 시 C1 연속을 만들기 위한 초기값)
    bool has_cmd_ = false;
    Pose cmd_pose_;
    Vec3 cmd_lin_{};
    Vec3 cmd_ang_{};
    int cmd_eef_ = 0;
    std::uint64_t n_switch_ = 0;
};

}  // namespace ctl
